"""Summarize existing paired TRAIN Jev scores; no API calls. -- PI/OpenAI"""
import argparse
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
    print('TRAIN_TABLE_READY',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    main(args.src,args.out)
