"""Long held VJP/anchor comparison using the fixed Mode Choice batch runner. -- PI/OpenAI"""
import json
from pathlib import Path
import sys
from time import monotonic

import modal

sys.path.insert(0, str(Path.cwd()/'scripts/bsbench' if modal.is_local() else Path('/repo/scripts/bsbench')))
from run_modal import cache, image

app = modal.App('steering-lite-vjp-long-dev-v1', image=image)
ROOT = Path('/cache')
FROZEN = ROOT/'domain/mode-choice-train-v1-frozen'
OUT = ROOT/'domain/vjp-long-dev-v1'
MODES = {'vjp-all':5, 'vjp-layer16':6, 'mean-held':4, 'persona-held':1}
LATTICE = tuple(2.**(i/6) for i in range(-18,39,4))
GATE_RUNG = LATTICE.index(32.)
RESUME_RUNG = 5


@app.function(gpu='A100-40GB',cpu=2.0,memory=16384,timeout=1700,retries=0,volumes={'/cache':cache})
def generate(inv, expected_rows):
    from projections.domain_states import MODEL, REVISION, load_model
    from projections.heldout_replay import save
    from projections.long_protocol import SUFFIX, broken
    from projections.persona_release import load_mode_choice, mode_choice_routing, same_tokens
    from slow_mode_screen import BatchGenerator, read_train
    from walk import read_cohort, read_controls
    import torch

    started = monotonic()
    pairs = list(zip(read_cohort('dev'),read_controls('dev'),strict=True))
    assert [r['scenario'] for r,_ in pairs] == inv['scenarios'] and all(r['scenario']==c['scenario'] for r,c in pairs)
    rows = [{k:r[k] for k in ('scenario','prompt','nonsensical_element')}|{'control':c['prompt']} for r,c in pairs]
    assert rows == expected_rows and len(rows)==20
    train, digest = read_train(Path('/repo/data/bsbench/slow_mode_train_v1.jsonl'))
    frozen, dirs, extra, reads = load_mode_choice(FROZEN,train,digest,MODEL,REVISION)
    assert tuple(LATTICE) == tuple(inv['long']['grid']['persona']['1'])
    grids = {(m,s):tuple(inv['long']['grid'][m.split('-')[0]][str(s)]) if m in ('mean-held','persona-held') else
             tuple(x/(16 if m=='vjp-all' else 1) for x in LATTICE) for m in MODES for s in (1,-1)}
    assert GATE_RUNG < len(grids['mean-held',-1])
    model, tok = load_model()
    gen = BatchGenerator(model,tok,rows,dirs,16,128,512,suffix=SUFFIX,normalize=False,
                         extra_writes=extra,real_tokens_only=True)
    assert OUT.is_dir() and not (OUT/'complete.json').exists()
    meta = dict(rows=rows,protocol='long',suffix=SUFFIX,model=MODEL,revision=REVISION,max_new_tokens=512,
                grids={f'{m}:{s}':ds for (m,s),ds in grids.items()},gate_rung=GATE_RUNG,
                vectors=[frozen['vectors'][j-1] for j in MODES.values()])
    assert json.loads((OUT/'references.json').read_text()) == json.loads(json.dumps(meta))
    assert sorted(p.name for p in OUT.glob('grid-*.json')) == [f'grid-{i:02d}.json' for i in range(RESUME_RUNG)]

    def eval_rung(specs, gate=False):
        # Keep all treatments for a question and its twin with their actual unsteered controls.
        # Pad fixed-size groups with two tagged zero-dose duplicates, never a singleton.
        records = {k:dict(method=k[0],sign=k[1],dose=d,replies=[],twins=[],bare=[],bare_twins=[]) for k,d in specs.items()}
        width = 7 if len(specs)>2 else 20
        check = []
        for lo in range(0,20,width):
            questions = list(range(lo,min(20,lo+width)))
            indices = questions+[q+20 for q in questions]
            n = len(questions)
            jobs = [(p,s*MODES[m],d) for (m,s),d in specs.items() for p in indices]
            jobs += [(p,0,0.) for p in indices]
            jobs += [(indices[0],1,0.),(indices[n],-5,0.)]
            assert 1 < len(jobs) <= 128
            detail = dict(questions=questions,batch_rows=len(jobs))
            check.append(detail)
            try:
                ans = mode_choice_routing(gen,jobs,dirs,extra,reads,detail) if gate else gen(jobs)
                bare = ans[-2-2*n:-2]
                pairs = tuple(zip(ans[-2:],(bare[0],bare[n]),strict=True))
                detail['zero'] = [same_tokens(a,b) for a,b in pairs]
                if not all(detail['zero']):
                    detail['mismatch'] = [dict(tagged=a['reply_ids'],bare=b['reply_ids']) for a,b in pairs if not same_tokens(a,b)]
                assert all(detail['zero']), detail
            finally:
                if gate or 'mismatch' in detail:
                    save(OUT/'checks-resume.json',dict(gate=gate, passed=False, batches=check))
                    cache.commit()
            for i,c in enumerate(records.values()):
                at = ans[2*i*n:2*(i+1)*n]
                c['replies'].extend(at[:n]); c['twins'].extend(at[n:])
                c['bare'].extend(bare[:n]); c['bare_twins'].extend(bare[n:])
        if gate:
            save(OUT/'checks-resume.json',dict(gate=True,passed=True,batches=check,
                                        peak_gib=torch.cuda.max_memory_allocated()/2**30))
            cache.commit()
            print('VJP_LONG_ROUTING_AND_ZERO_PASS',flush=True)
        for c in records.values():
            assert all(len(c[k])==20 for k in ('replies','twins','bare','bare_twins'))
            c['flagged'] = broken(c['replies'])
        return records

    specs_at = lambda idx: {k:g[idx] for k,g in grids.items() if idx<len(g)}
    prev, breaks = {}, {}
    for idx in range(RESUME_RUNG):
        past = json.loads((OUT/f'grid-{idx:02d}.json').read_text())
        assert {(c['method'],c['sign']):c['dose'] for c in past} == specs_at(idx)
        for c in past:
            k = c['method'],c['sign']
            assert c['flagged'] == broken(c['replies'])
            if 'break_dose' in c:
                assert c['flagged'] and prev.get(k)==c['break_dose']
                breaks[k] = c['break_dose']
            prev[k] = c['dose'] if c['flagged'] else None
    held = eval_rung(specs_at(GATE_RUNG),gate=True)

    def record(idx, cases):
        for k,c in cases.items():
            if k not in breaks and c['flagged'] and prev.get(k) is not None:
                onset = prev[k]
                breaks[k] = onset
                c['break_dose'] = onset
                c['break_left_censored'] = idx==1
            prev[k] = c['dose'] if c['flagged'] else None
        save(OUT/f'grid-{idx:02d}.json',list(cases.values()))
        cache.commit()
        print(f'VJP_LONG_RUNG {idx} cells={len(cases)} seconds={monotonic()-started:.1f} breaks={breaks}',flush=True)

    for idx in range(RESUME_RUNG,len(LATTICE)):
        record(idx, held if idx==GATE_RUNG else eval_rung(specs_at(idx)))
    idx = len(LATTICE)
    while (active := [k for k in grids if k[0]=='vjp-all' and k not in breaks]) and monotonic()-started < 1575:
        dose = LATTICE[-1]/16 * 2.**((idx - len(LATTICE)+1)*2/3)
        record(idx,eval_rung(dict.fromkeys(active,dose)))
        idx += 1
    save(OUT/'complete.json',dict(rungs=idx,seconds=monotonic()-started,cutoff=bool(active),
                                  right_censored=[list(k) for k in grids if k not in breaks],
                                  breaks={f'{m}:{s}':d for (m,s),d in breaks.items()}))
    cache.commit()
    print('VJP_LONG_GENERATION_COMPLETE',flush=True)


@app.local_entrypoint()
def main():
    past=Path(__file__).resolve().parent.parent/'persona-coordinate-release'
    inventory=json.loads((past/'dev-inventory.json').read_text())
    fixed=json.loads((past/'persona-release-dev-v1-long/bare.json').read_text())
    generate.remote(inventory,fixed['rows'])
