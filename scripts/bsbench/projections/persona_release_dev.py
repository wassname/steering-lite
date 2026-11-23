"""Paired block-16 held/released dev curves. — PI/OpenAI"""
from pathlib import Path
from time import monotonic

from loguru import logger

from data import GEN
from slow_mode_screen import BatchGenerator
from .heldout_replay import save
from .long_protocol import SUFFIX, broken
from .persona_release import METHODS


def run_dev(model, tokenizer, rows, dirs, inventory, protocol, out: Path, checkpoint):
    cap, suffix = {'short': (GEN['max_new_tokens'],GEN['suffix']), 'long': (512,SUFFIX)}[protocol]
    out.mkdir(parents=True,exist_ok=False)
    n=len(rows)
    assert len({r['scenario'] for r in rows})==n
    gen=BatchGenerator(model,tokenizer,rows,dirs,16,128,cap,suffix=suffix,normalize=False)
    start=monotonic()
    bare=gen([(i,0,0.) for i in range(2*n)])
    save(out/'bare.json',dict(rows=rows,replies=bare,protocol=protocol,cap=cap,suffix=suffix,inventory=inventory))
    checkpoint()

    def run_cells(specs):
        jobs,mask,bounds=[],[],[]
        for method,j,stop,sign,dose in specs:
            count=2*n if j!=3 and sign==-1 else n
            bounds.append((len(jobs),len(jobs)+count))
            jobs.extend((i,sign*j,dose) for i in range(count))
            mask.extend([cap if stop is None else stop]*count)
        replies=gen(jobs,mask)
        records={}
        for (m,j,stop,s,d),(lo,hi) in zip(specs,bounds,strict=True):
            records[m,s,d]=dict(method=m,sign=s,dose=d,release_after=stop,
                replies=replies[lo:lo+n],twins=replies[lo+n:hi],flagged=broken(replies[lo:lo+n]))
        for (m,s,d),rec in records.items():
            stop=rec['release_after']
            if stop is None:
                continue
            ref=records[m.split('-')[0]+'-held',s,d]
            rec['prefix_mismatches']=[i for i,(a,b) in enumerate(zip(rec['replies']+rec['twins'],ref['replies']+ref['twins'],strict=True))
                if a['reply_ids'][:stop]!=b['reply_ids'][:stop]]
            if rec['prefix_mismatches']:
                logger.warning('DEV prefix mismatch: {} {} {} {}',protocol,m,s,d)
        return list(records.values())

    all_grid={d for sides in inventory['grid'].values() for seq in sides.values() for d in seq}
    anchor=inventory['anchor']
    order=[anchor,*sorted(all_grid-{anchor})]
    tested={}
    for i,dose in enumerate(order):
        specs=[(m,j,k,s,dose) for m,j,k in METHODS for s in (1,-1)
               if dose in inventory['grid'][m.split('-')[0]][str(s)] or (dose==anchor and m.startswith('mean-') and s==1)]
        cells=run_cells(specs)
        save(out/f'dose-{i:02d}.json',cells)
        tested.update({(a['method'],a['sign'],a['dose']):a for a in cells})
        checkpoint()
        logger.info('RELEASE_DEV protocol={} dose={} signed_cells={} seconds={:.1f}',protocol,dose,len(cells),monotonic()-start)
    if protocol=='long':
        onsets={}
        for m,j,k in METHODS:
            family=m.split('-')[0]
            for s in (1,-1):
                grid=inventory['grid'][family][str(s)]
                flagged=[tested[m,s,d]['flagged'] for d in grid]
                idx=next((i for i in range(len(flagged)-1) if flagged[i] and flagged[i+1]),None)
                if idx is not None and idx>0:
                    onsets[m,s]=.67*grid[idx]
        for s in (1,-1):
            for family in ('persona','mean','random'):
                existing={d for (m,sg),d in onsets.items() if sg==s and m.startswith(family+'-')}
                if not existing:
                    continue
                spec=[(m,j,k,s,d) for m,j,k in METHODS if m.startswith(family+'-') for d in sorted(existing) if (m,s,d) not in tested]
                if spec:
                    probe=run_cells(spec)
                    save(out/f'fractions-{family}-{s}.json',probe)
                    checkpoint()
    save(out/'complete.json',dict(protocol=protocol,grid=inventory['grid'],elapsed_s=monotonic()-start))
    checkpoint()
