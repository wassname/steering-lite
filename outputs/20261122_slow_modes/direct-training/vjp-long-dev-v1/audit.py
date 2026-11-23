"""Recompute observed endpoints from saved request keys and exact claims scores, offline. -- PI/OpenAI"""
from decimal import Decimal
import json
from pathlib import Path

import numpy as np

O=Path(__file__).resolve().parent
T=O.parent


def read(p):
    return json.loads(p.read_text())


def main():
    audit=read(O/'question-scores.json')
    assert len(audit['scenarios'])==len(set(audit['scenarios']))==20
    assert len(audit['rows'])>=116
    need={k for r in audit['rows'] for field in ('pair_keys','control_keys') for pair in r[field] for k in pair}
    need|={k for r in audit['rows'] for k in r['engagement_keys']}
    scored={}
    cost=Decimal(0)
    n_fresh=0
    for path in (O/'judge/ratings.jsonl', *(T/x for x in (
        'persona-coordinate-release/dev-long-score/ratings.jsonl',
        'persona-coordinate-release/dev-long-score/loop-audit/ratings.jsonl',
        'persona-coordinate-release/explain/ratings.jsonl',
        'long-stability-score/ratings.jsonl', 'long-stability-score/bare/ratings.jsonl'))):
        if not path.is_file() and path!=O/'judge/ratings.jsonl':
            continue
        for line in path.open():
            r=json.loads(line)
            if path==O/'judge/ratings.jsonl':
                cost+=Decimal(str(r['usage']['cost']))
                n_fresh+=1
                assert r['key'] in need and r['key'] not in scored
            if r['key'] in need and r['model'] in ('typesafe/jev-1.13','typesafe/jev-1.13-20260917'):
                scored.setdefault(r['key'],r['answers'])
    assert scored.keys()==need
    bill=read(O/'judge/billing.json')
    assert n_fresh>2366 and bill['remaining_requests']==0
    prefix=read(O/'question-scores-first-five.json')['rows']
    assert len(prefix)==40
    prefix_keys={k for r in prefix for field in ('pair_keys','control_keys') for pair in r[field] for k in pair}
    prefix_keys|={k for r in prefix for k in r['engagement_keys']}
    with (O/'judge/ratings.jsonl').open() as f:
        from itertools import islice
        from hashlib import sha256
        old=list(islice(f,2366))
        assert sha256(''.join(old).encode()).hexdigest()==(O/'judge/ratings-first-five.sha256').read_text().split()[0]
        assert not any(json.loads(line)['key'] in prefix_keys for line in f)
    assert abs(float(cost)-bill['cumulative_request_cost'])<1e-10 and cost<=1
    curves={(r['method'],r['side']):r for r in read(O/'stability.json')}
    rows={(r['method'],r['side'],r['dose']):r for r in audit['rows']}
    assert len(rows)==len(audit['rows']) and len(curves)==8
    for (m,s),c in curves.items():
        first=next((a['dose'] for a,b in zip(c['curve'],c['curve'][1:]) if a['mechanical_flag'] and b['mechanical_flag']),None)
        assert c['window']['break_dose']==first
        assert (c['window']['break_status']=='right censored')==(first is None)
        loop=next((dict(dose=p['dose'],loops=p['loops']) for p in c['curve'] if p['loops']>5),None)
        assert c['window']['jev_loop_threshold']==loop
        for point in c['curve']:
            r=rows[m,s,point['dose']]
            a,b=([scored[k] for k in ks] for ks in zip(*r['pair_keys'],strict=True))
            e=np.array([(x['premise_change']['score']-y['premise_change']['score'])/2 for x,y in zip(a,b,strict=True)])
            d=np.array([(x['off_axis']['score']+y['off_axis']['score'])/2 for x,y in zip(a,b,strict=True)])
            if s=='-C':
                e=-e-3*np.array([scored[y]['control']['probabilities']['claims_nonsense']-
                                     scored[x]['control']['probabilities']['claims_nonsense'] for x,y in r['control_keys']])
            np.testing.assert_allclose(e,r['effect'],rtol=0,atol=1e-12)
            np.testing.assert_allclose(d,r['other'],rtol=0,atol=1e-12)
            np.testing.assert_allclose([e.mean(),d.mean()],[point['prem_effect'],point['other']],rtol=0,atol=1e-12)
            loops=sum(scored[k]['failures']['choice'][0]=='1' for k in r['engagement_keys'])
            assert point['loops']==loops
    selected=read(O/'selected.json')
    assert len(selected)==16
    for r in selected:
        ps=curves[r['method'],'+C' if r['sign']>0 else '-C']['curve']
        eligible=[p for p in ps if p['other']<=r['cap']]
        assert r['point']==(max(eligible,key=lambda p:(p['prem_effect'],-p['other'],-p['dose'])) if eligible else None)
    assert len(read(O/'paired-intervals.json'))==16
    print(f'Checked {20*len(rows)} paired effects, {len(rows)} cells, 16 endpoint slots and eight signed curves; {len(need)-n_fresh} historical cached and {n_fresh} billed requests across both attempts; exact Jev ${cost}. No prefix keys rerated.')


if __name__=='__main__':
    main()
