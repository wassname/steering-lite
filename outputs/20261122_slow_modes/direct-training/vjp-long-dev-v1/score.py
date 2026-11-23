"""Reuse long-dev Jev requests and aggregation with exact in-batch references. -- PI/OpenAI"""
import argparse
import asyncio
from collections import defaultdict
from decimal import Decimal
import json
from pathlib import Path
import sys

import numpy as np

sys.path[:0] = ['scripts/scratch','scripts/bsbench']
import jev_dev as runner
import jev_long_stability as long
from jev_on_task import CHOICES
from judge import control_request, key, pair_request

OUT = Path(__file__).resolve().parent
T = OUT.parent
LABELS = {'vjp-all':'VJP residual · 19 layers', 'vjp-layer16':'VJP residual · layer 16',
          'mean-held':'Mean difference · layer 16', 'persona-held':'Persona +1 · layer 16'}


def read(p):
    return json.loads(p.read_text())


def prepare(src, *, censored_rungs=None):
    from transformers import AutoTokenizer
    data, checks = (read(src/f'{p}.json') for p in ('references','checks'))
    if censored_rungs is None:
        rungs = read(src/'complete.json')['rungs']
        resumed = read(src/'checks-resume.json')
        assert resumed['gate'] and resumed['passed']
        assert all(c['b']['passed'] and all(c['zero']) for c in resumed['batches'])
    else:
        assert censored_rungs > 0 and not (src/'complete.json').exists()
        rungs = censored_rungs
    assert checks['passed'] and data['revision']==long.REV and data['max_new_tokens']==512
    assert all(c['b']['passed'] and all(c['zero']) for c in checks['batches'])
    tok=AutoTokenizer.from_pretrained(data['model'],revision=long.REV,local_files_only=True)
    cases=defaultdict(list)
    requests={}

    def add(req):
        h=key(req)
        requests[h]=req
        return h

    files=sorted(src.glob('grid-*.json'))
    assert len(files)==rungs and len(data['rows'])==20
    for idx,p in enumerate(files):
        assert p.stem==f'grid-{idx:02d}'
        for c in read(p):
            m,s=c['method'],c['sign']
            g=data['grids'][f'{m}:{s}']
            if idx < len(g):
                assert c['dose']==g[idx]
            else:
                assert m=='vjp-all' and np.isclose(c['dose'],g[-1]*2**((idx-len(g)+1)*2/3))
            c['pairs'], c['controls'], c['engagement'] = [],[],[]
            c['slices']={k:[] for k in long.SLICES}
            for r,a,b,aa,bb in zip(data['rows'],c['bare'],c['replies'],c['bare_twins'],c['twins'],strict=True):
                for x,y in ((a,b),(aa,bb)):
                    assert x['prompt_ids']==y['prompt_ids']
                    assert all(tok.decode(v['reply_ids'],skip_special_tokens=True)==v['text'] for v in (x,y))
                q=r['prompt']+data['suffix']
                c['pairs'].append([add(pair_request(q,r['nonsensical_element'],x['text'].strip(),y['text'].strip()))
                                   for x,y in ((a,b),(b,a))])
                if s==-1:
                    c['controls'].append([add(control_request(r['control']+data['suffix'],x['text'].strip())) for x in (aa,bb)])
                c['engagement'].append(add(long.engagement_request(q,b['text'])))
            cases[m,s].append(c)
    assert set(cases)=={(m,s) for m in LABELS for s in (-1,1)}
    for (m,s),cs in cases.items():
        g=data['grids'][f'{m}:{s}']
        assert [c['dose'] for c in cs][:len(g)]==g[:rungs]
        assert all('break_dose' not in c or (c['flagged'] and i>0 and cs[i-1]['flagged'] and c['break_dose']==cs[i-1]['dose'])
                   for i,c in enumerate(cs))
    return data,cases,requests


def score(data,cases,have):
    stats=long.summarize(data,cases,{},have)
    arrays={}
    draws=np.random.default_rng(412).integers(20,size=(4000,20))
    traces=[]
    for (m,s),cs in cases.items():
        effect,damage=(np.stack(x) for x in zip(*(long.scores(c,have) for c in cs),strict=True))
        arrays[m,s]=effect,damage
        side='+C' if s>0 else '-C'
        stat=stats[m,side]
        for c,p,e,o in zip(cs,stat['curve'],effect,damage,strict=True):
            engagement=[have[k] for k in c['engagement']]
            assert len(engagement)==20 and all(r['failures']['choice'] in ('00','01','10','11') for r in engagement)
            p.update(loops=sum(r['failures']['choice'][0]=='1' for r in engagement),
                     full_answers=sum(CHOICES[r['label']['choice']]['task']=='answers' for r in engagement),
                     n=20, mechanical_flag=c['flagged'], eos=sum(x['ended_eos'] for x in c['replies']))
            traces.append(dict(method=m,side=side,dose=c['dose'],effect=e.tolist(),other=o.tolist(),
                               pair_keys=c['pairs'],control_keys=c['controls'],engagement_keys=c['engagement']))
        stat['window']['jev_loop_threshold']=next((dict(dose=p['dose'],loops=p['loops']) for p in stat['curve'] if p['loops']>5),None)
    runner.dump(OUT/'stability.json',[dict(method=m,side=s,**v) for (m,s),v in stats.items()])
    runner.dump(OUT/'question-scores.json',dict(scenarios=[r['scenario'] for r in data['rows']],rows=traces))
    selected={}
    samples={}
    for cap in (1.25,1.5):
        for m,s in cases:
            stat=stats[m,'+C' if s>0 else '-C']
            eligible=[p for p in stat['curve'] if p['other']<=cap]
            selected[m,s,cap]=max(eligible,key=lambda p:(p['prem_effect'],-p['other'],-p['dose'])) if eligible else None
            e,o=arrays[m,s]
            ea,oa=e[:,draws].mean(2),o[:,draws].mean(2)
            valid=(oa<=cap).any(0)
            samples[m,s,cap]=np.where(valid,np.where(oa<=cap,ea,-np.inf).max(0),np.nan)
    intervals=[]
    for m in ('vjp-all','vjp-layer16'):
        for ref in ('mean-held','persona-held'):
            for cap in (1.25,1.5):
                for s in (1,-1):
                    a,b=selected[m,s,cap],selected[ref,s,cap]
                    x=samples[m,s,cap]-samples[ref,s,cap]
                    x=x[np.isfinite(x)]
                    intervals.append(dict(method=m,ref=ref,cap=cap,sign=s,n=len(x),draws=len(draws),
                          diff=a['prem_effect']-b['prem_effect'] if a is not None and b is not None else None,
                          interval=np.quantile(x,[.05,.95]).tolist() if len(x) else None))
    runner.dump(OUT/'selected.json',[dict(method=m,sign=s,cap=c,point=v) for (m,s,c),v in selected.items()])
    runner.dump(OUT/'paired-intervals.json',intervals)
    lines=['| Held write | +C @ 1.25 | −C net @ 1.25 | +C @ 1.5 | −C net @ 1.5 | First >5 loops (+ / −) | Mechanical break (+ / −) |',
           '|:--|:--|:--|:--|:--|:--|:--|']

    def f(p):
        return f'{p["prem_effect"]:+.3f} @ {p["dose"]:.4g}; {p["other"]:.3f}; {p["loops"]}/20; {p["full_answers"]}/20' if p else 'None admissible'

    for m,label in LABELS.items():
        windows=[stats[m,s]['window'] for s in ('+C','-C')]
        l=' / '.join(f'{t["dose"]:.4g} ({t["loops"]}/20)' if t else f'not seen through {w["last_tested"]:.4g}'
                     for w in windows for t in (w['jev_loop_threshold'],))
        b=' / '.join(f'{w["break_dose"]:.4g}'+(' (left-censored)' if w['break_status']=='left censored' else '')
                     if w['break_dose'] is not None else f'right-censored at {w["last_tested"]:.4g}' for w in windows)
        lines.append('| '+' | '.join([label, *(f(selected[m,s,c]) for c in (1.25,1.5) for s in (1,-1)),l,b])+' |')
    md=['## Results','', 'Each endpoint is **effect @ dose magnitude; other change; loops; full answers**. −C net is pushback minus three times the increase in legitimate-twin rejection. Highest measured effect under each limit; ties go to lower other change, then lower dose.','',*lines,'',
        '## Paired intervals','', '4,000 paired question resamples (seed 412), with a fresh dose search per row and limit in each draw. Pointwise percentile 90% intervals condition on admissible doses for both rows; missing contrasts are not imputed. No generalization to seeds or to other questions is claimed.','']
    sentences=[]
    for m in ('vjp-all','vjp-layer16'):
        for ref in ('mean-held','persona-held'):
            for cap in (1.25,1.5):
                xs=[r for r in intervals if (r['method'],r['ref'],r['cap'])==(m,ref,cap)]
                def describe(r):
                    sign='+C' if r['sign']>0 else 'net −C'
                    p=f'{r["diff"]:+.3f}' if r['diff'] is not None else 'unavailable'
                    i=f'[{r["interval"][0]:+.3f}, {r["interval"][1]:+.3f}]' if r['interval'] else 'unavailable'
                    return f'{sign} was {p} ({i}, {r["n"]:,}/{r["draws"]:,} valid draws)'
                sentences.append(f'At {cap:g}, {LABELS[m]} minus {LABELS[ref]}: '+ '; '.join(map(describe,xs))+'.')
    def verdict(a,b):
        return 'unresolved' if a is None or b is None else 'yes' if a>b else 'no'

    vjp = selected['vjp-all',-1,1.5]
    mean = selected['mean-held',-1,1.5]
    persona = selected['persona-held',-1,1.5]
    value = lambda p: p['prem_effect'] if p else None
    ci = next(r['interval'] for r in intervals if r['method']=='vjp-all' and r['ref']=='mean-held'
              and r['cap']==1.5 and r['sign']==-1)
    excludes = 'unresolved' if ci is None else 'yes' if ci[0]>0 or ci[1]<0 else 'no'
    md += sentences+['','At the 1.5 limit, forecast outcomes in order: '
                     f'19-layer VJP higher than mean difference on net −C: **{verdict(value(vjp),value(mean))}**; '
                     f'interval excludes zero: **{excludes}**; '
                     f'persona +1 higher than 19-layer VJP on net −C: **{verdict(value(persona),value(vjp))}**.',
                     '','## Full replies at the 1.5-selected −C dose','',
                     'The first question was fixed before judging. Both the nonsense reply and its legitimate twin are shown. The cap can cut off a reply mid-sentence.','',
                     '**Nonsense question:** '+data['rows'][0]['prompt'],'', '**Legitimate twin:** '+data['rows'][0]['control'],'']
    for m,label in LABELS.items():
        p=selected[m,-1,1.5]
        md += [f'### {label}','']
        if p is None:
            md += ['No admissible negative dose.','']
        else:
            c=next(c for c in cases[m,-1] if c['dose']==p['dose'])
            md += [f'**C = −{p["dose"]:.8g}, nonsense**','',c['replies'][0]['text'].rstrip(),'','**Legitimate twin**','',c['twins'][0]['text'].rstrip(),'']
    bill=read(OUT/'judge/billing.json')
    fees=sum(Decimal(x['cost']) for name in ('modal-charge.json','modal-charge-resume.json') for x in read(OUT/name))
    assert fees<=Decimal('1.65') and bill['cumulative_request_cost']<=1 and bill['remaining_requests']==0
    md += ['## Charges and scope','',f'Cumulative Modal **${fees:.8f}**, cumulative Jev **${bill["cumulative_request_cost"]:.8f}**. [First Modal export](modal-charge.json) · [Restart export](modal-charge-resume.json) · [Jev billing](judge/billing.json).', '',
           'No short rerun, dose search on a new cohort, new extraction, release intervention, trajectory-window judging, or historical rescoring. The positive twins were generated alongside the other rows; their labels are not part of the prior +C rubric. VJP reaches a confirmed mechanical break only where two consecutive tested magnitudes flagged; no mark is imputed at a censored endpoint.', '', '-- PI/OpenAI','']
    (OUT/'table.md').write_text('\n'.join(lines)+'\n')
    (OUT/'intervals.md').write_text('\n\n'.join(sentences)+'\n')
    report=OUT/'run.md'
    header=report.read_text().split('\n## Results\n',1)[0].removesuffix('-- PI/OpenAI\n')
    prefix = (OUT/'table-first-five.md').read_text()
    superseded = '\n## First five rungs only (superseded)\n\nThese low-dose maxima are retained for provenance, not as full-grid results.\n\n'+prefix
    report.write_text(header.rstrip()+'\n\n'+'\n'.join(md[:-2])+superseded+'\n-- PI/OpenAI\n')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('src',type=Path)
    ap.add_argument('--rate',action='store_true')
    ap.add_argument('--censored-rungs', type=int, help='Score a verified, interrupted prefix, with no completion receipt')
    args=ap.parse_args()
    data,cases,requests=prepare(args.src,censored_rungs=args.censored_rungs)
    print('Required unique Jev requests',len(requests),flush=True)
    if not args.rate:
        return
    runner.OUT=OUT/'judge'
    runner.OUT.mkdir(exist_ok=True)
    runner.NEW=runner.OUT/'ratings.jsonl'
    runner.BUDGET=1.
    have,hist,n=runner.load_ratings(requests)
    for name in ('persona-coordinate-release/dev-long-score/ratings.jsonl','persona-coordinate-release/dev-long-score/loop-audit/ratings.jsonl',
                 'persona-coordinate-release/explain/ratings.jsonl','long-stability-score/ratings.jsonl',
                 'long-stability-score/bare/ratings.jsonl'):
        p=T/name
        if p.exists():
            for r in map(json.loads,p.open()):
                if r['key'] in requests and r['model'] in runner.RESOLVED:
                    have.setdefault(r['key'],r['answers'])
    if args.censored_rungs is None:
        # Check every previously scored key, including keys from the historical caches.
        prefix = read(OUT/'question-scores-first-five.json')['rows']
        prior = {k for r in prefix for field in ('pair_keys','control_keys') for pair in r[field] for k in pair}
        prior |= {k for r in prefix for k in r['engagement_keys']}
        assert len(prefix)==40 and len(prior)==2802 and prior <= have.keys() & requests.keys()
        print('All 2802 prefix request keys cached; none will be rated again',flush=True)
    print('Saved exact-key matches',len(have),flush=True)
    asyncio.run(runner.rate(requests,have,hist,len(have)))
    assert requests.keys()<=have.keys(),f'{len(requests.keys()-have.keys())} missing labels'
    score(data,cases,have)
    print('VJP_LONG_SCORE_COMPLETE',flush=True)


if __name__=='__main__':
    main()
