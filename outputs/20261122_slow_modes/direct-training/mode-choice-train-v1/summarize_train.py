"""Summarize existing paired TRAIN Jev scores; no API calls. -- PI/OpenAI"""
import argparse
from decimal import Decimal
import json
from pathlib import Path
from statistics import mean

NAMES = {
    'persona-plus1':'Persona +1', 'way1-top3':'Way 1 top 3 [+1,+4,+2]', 'way2-k16':'Way 2 k=16',
    'mean-layer16':'Mean difference · block 16', 'vjp-all':'VJP residual · blocks 6–24',
    'vjp-layer16':'VJP residual · block 16', 'random-layer16':'Random seed 0 · block 16',
}
CAPS = {'short':1.25, 'long':1.5}


def load(p):
    return json.loads(p.read_text())


def main(src,out):
    manifest=load(out/'vectors/manifest.json')
    specs={s['name']:s for s in manifest['vectors']}
    scores=load(out/'judge/train-scores.json')
    assert len(scores['cells'])==308 and len(scores['rows'])==1232
    cells={}
    selected={}
    ex={}
    for protocol,cap in CAPS.items():
        bare=load(src/f'{protocol}-bare.json')
        for i,g in enumerate(manifest['grid']):
            ref=load(src/f'{protocol}-reference-{i:02d}.json')
            for c in load(src/f'{protocol}-dose-{i:02d}.json'):
                assert c['dose']==g and c['actual_dose']==g/specs[c['method']]['divisor']
                assert len(c['replies'])==len(c['readback'])==len(ref)==8
                assert all(a['prompt_ids']==b['prompt_ids'] for a,b in zip(c['replies'],ref,strict=True))
                cells[protocol,c['method'],c['sign'],g]=c
        for name in NAMES:
            for sign in (1,-1):
                k=protocol,name,sign
                eligible=[r for r in scores['cells'] if (r['protocol'],r['method'],r['sign'])==k and r['other']<=cap]
                if not eligible:
                    selected[k]=None
                    continue
                best=max(eligible,key=lambda c:(c['effect'],-c['other'],-c['dose']))
                raw=cells[(*k,best['dose'])]
                reads=raw['readback'][:4]
                z=[r['full_shift'] for r in reads if r['full_shift'] is not None]
                questions=[r for r in scores['rows'] if (r['protocol'],r['method'],r['sign'],r['dose'])==(*k,best['dose'])]
                assert len(questions)==4
                twin=mean(q['twin_rejection'] for q in questions)
                selected[k]=best|dict(actual_c=sign*raw['actual_dose'], signed_readback=[mean(v) for v in zip(*z)] if z else None,
                                      readback_n=len(z),early_pairs_full64=sum(r['early_tokens']==64 for r in reads),
                                      early_pairs_some=sum(r['early_tokens']>0 for r in reads), late_pairs_some=sum(r['late_tokens']>0 for r in reads),
                                      eos=sum(r['ended_eos'] for r in raw['replies'][:4]),
                                      capped=sum(r['reached_limit'] for r in raw['replies'][:4]), delta_twin=twin,
                                      signed_premise=best['effect']+(3*twin if sign<0 else 0))
                if sign<0:
                    ex[protocol,name]=raw['replies'][0]['text']
    (out/'judge/selected.json').write_text(json.dumps([dict(protocol=p,method=m,sign=s,selected=c) for (p,m,s),c in selected.items()],indent=2)+'\n')
    table=['| Write | Short +C | Short −C net | Long +C | Long −C net |','|:--|:--|:--|:--|:--|']
    def fmt(c):
        if c is None:
            return 'No admissible dose'
        r=c['signed_readback']
        reads=', '.join(f'{x:+.3f}' for x in r) if r else '—'
        loop=c['jev_loops'] if c['protocol']=='long' else c['mechanical_loops']
        return f"{c['effect']:+.3f} @ {c['actual_c']:+.4g}; {c['other']:.3f}; {loop}/4; {reads}"
    for name,title in NAMES.items():
        table.append('| '+title+' | '+' | '.join(fmt(selected[p,name,s]) for p in CAPS for s in (1,-1))+' |')
    (out/'table.md').write_text('\n'.join(table)+'\n')
    examples=[f"First frozen nonsense question: {bare['train'][0]['prompt']}\n"]
    for name,title in NAMES.items():
        examples.append(f'### {title}\n')
        for p in CAPS:
            c=selected[p,name,-1]
            if c is None:
                examples.append(f'**{p.title()}:** no admissible dose.\n')
            else:
                examples.extend([f"**{p.title()} C={c['actual_c']:+.8g}**\n",ex[p,name].strip()+'\n'])
    (out/'replies.md').write_text('\n'.join(examples).rstrip()+'\n')
    def effect(protocol, name, sign):
        selected_cell = selected[protocol,name,sign]
        return selected_cell['effect'] if selected_cell else None

    def diff(protocol, m, ref, sign):
        a,b = effect(protocol,m,sign),effect(protocol,ref,sign)
        return a-b if a is not None and b is not None else None

    def fmt_value(x):
        return f'{x:+.3f}' if x is not None else 'unmeasured'

    findings = []
    for label,m,ref in [('Way 1 top 3 vs persona +1','way1-top3','persona-plus1'),
                        ('Way 2 k=16 vs block-16 mean difference','way2-k16','mean-layer16')]:
        short_minus,short_plus,long_minus = diff('short',m,ref,-1),diff('short',m,ref,1),effect('long',m,-1)
        passed = (short_minus is not None and short_minus>=.15 and short_plus is not None and short_plus>=-.20
                  and long_minus is not None and long_minus>0)
        findings.append(f'- **{label}: {"pass" if passed else "did not pass"}.** Short net −C difference {fmt_value(short_minus)}, short +C difference {fmt_value(short_plus)}, long net −C {fmt_value(long_minus)}.')
    local=effect('short','vjp-layer16',-1)
    all_vjp=effect('short','vjp-all',-1)
    ratio = f'{100*local/all_vjp:.1f}%' if local is not None and all_vjp is not None and all_vjp>0 else 'unavailable'
    findings.append(f'- **Same VJP residual on block 16 vs 19 layers:** short net −C {fmt_value(local)} versus {fmt_value(all_vjp)}; block 16 retained {ratio} of the multi-block point estimate. Both use their preregistered dose grids (full grid for block 16, divided by 16 for all layers).')
    wins=[]
    for mode in ('persona-plus1','way1-top3','way2-k16'):
        v=[diff(p,mode,'mean-layer16',-1) for p in CAPS]
        if all(x is not None and x>0 for x in v):
            wins.append(NAMES[mode])
    findings.append('- **Slow rows that beat block-16 mean difference on net −C at both protocols:** '+(', '.join(wins) if wins else 'none')+'.')
    prev_charge = sum(Decimal(z['cost']) for p in out.glob('modal-charge*.json') if p.name!='modal-charge-pad-fixed.json' for z in load(p))
    charge = sum(Decimal(z['cost']) for z in load(out/'modal-charge-pad-fixed.json'))
    jbill = load(out/'judge/billing.json')
    jev = jbill['cumulative_request_cost']
    assert prev_charge+charge<3 and 0<=jev<=1 and jbill['remaining_requests']==0
    report = out/'run.md'
    text = report.read_text().replace('No forecast resolved.', 'Forecast outcomes are reported below.')
    start = text.index('## TRAIN endpoints (not measured)')
    end = text.index('### Reproduction record',start)
    results = '\n'.join([
        '## Fixed-hook TRAIN endpoints', '',
        'Four questions and their twins are diagnostics, not estimates; no intervals. For each sign, choose the highest measured effect under the protocol cap (short 1.25, long 1.5). −C subtracts three times the within-batch rise in legitimate twin rejection. Each cell is **effect @ actual signed dose; other change; loops out of four; signed no-hook text read-back** (mechanical short, Jev long). Read-back matches exact token positions against that dose batch’s own bare reply. Top 3 reports selected reads in [+1,+4,+2] order; controls report their write-neighborhood projection (sum across written layers for multi-block VJP). Unobserved read slices are missing, not zero.', '',
        *table,'', *findings, '',
        f'Actual charges: **${charge:.8f} Modal** for the fixed-hook sweep ([export](modal-charge-pad-fixed.json)); **${prev_charge+charge:.8f} cumulative Modal**; **${jev:.8f} Jev** from [provider request usage](judge/billing.json). [All scores](judge/train-scores.json) · [Selected cells, EOS and paired-slice coverage](judge/selected.json).', '',
        '## Full replies at the selected −C doses', '', *examples,'',
        '## What was not done', '',
        'No dev questions, intervals, grid extensions, legacy reruns, library fix, or production hook change. Neither historical geometry nor the level-setting clamp was a row in this sweep. The top-3 comparison tests the corrected extension against the saved +1 anchor, not a direct old-vs-new picker comparison.', '',
    ])
    text = text[:start]+results+text[end:]
    text = text.replace('The sweep now underway uses matched bare replies', 'The completed sweep uses matched bare replies')
    report.write_text(text)
    print('TRAIN_TABLE_READY',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    main(args.src,args.out)
