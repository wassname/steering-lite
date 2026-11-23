"""Freeze the prescribed TRAIN rows using the saved CPU audit estimators. -- PI/OpenAI"""
import csv
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import torch
from safetensors.torch import save_file

sys.path[:0] = ['scripts/scratch', 'scripts/bsbench']
import audit_mode_choice as a
from projections.persona_release import load_inputs
from projections.domain_states import MODEL, REVISION
from slow_mode_screen import read_train
from steering_lite import Vector

OUT = Path(__file__).resolve().parent
TRAIN = Path('data/bsbench/slow_mode_train_v1.jsonl')
P = a.T / 'persona-coordinate-release/persona-release-train-v1'


def main():
    train, digest = read_train(TRAIN)
    old = a.load_json(P / 'complete.json')
    for name, cap, suffix in old['protocols']:
        prior = a.load_json(P / f'{name}-bare.json')
        assert prior['train'] == train and (prior['cap'], prior['suffix']) == (cap, suffix)
    b8 = a.basis(a.D / 'raw_rank8/8e23f2b9bededd6ead09b02a3e189ac900c41026f51dd53428d2ec49cbea14c6.safetensors', 8)
    b64 = a.basis(a.D / 'raw/7f09c60448cfe0727ca5746f66bfd30ce47d645f19ed91ef08565a23d1fb85de.safetensors', 64)
    rows, states, part = a.persona_data(b8, b64)
    fit, held = [[s for s,p in zip(states, part, strict=True) if use(p)] for use in (lambda x:x>=0, lambda x:x<0)]
    traces = [(s - b8['mean'].astype('f')) @ b8['read'].astype('f').T for s in fit]
    dz = a.paired(*a.paired_means([x.astype('d') for x in traces]))[1]
    assert a.signed(dz, 3) == [1,4,2]
    ix = [0, 3, 1]
    pc = a.unit(b64['inv'].T[::-1]).T
    way2 = a.estimate(fit, pc, 16, 'all')
    assert np.isfinite(way2['condition']) and way2['condition'] < 100
    half_cosines = []
    for seed in (0,1,2):
        if seed == 0:
            left = {a.group(r) for r,p in zip(rows, part, strict=True) if p == 0}
        else:
            by = defaultdict(set)
            for r,p in zip(rows, part, strict=True):
                if p >= 0:
                    g = a.group(r)
                    by[g[0]].add(g)
            rng = torch.Generator().manual_seed(seed)
            left = set()
            for _, names in sorted(by.items()):
                pool = sorted(names)
                left.update(pool[i] for i in torch.randperm(len(pool), generator=rng)[:len(pool)//2].tolist())
        halves = [[s for s,p,r in zip(states,part,rows,strict=True) if p>=0 and (a.group(r) in left)==is_left]
                  for is_left in (True, False)]
        l,r = [a.estimate(h,a.independent_pc(h),16,'all') for h in halves]
        half_cosines.append(a.cosine(l['write'],r['write']))
    assert min(half_cosines) >= .85, half_cosines
    held_traces = [s @ way2['read'] - way2['mean'] @ way2['read'] for s in held]
    _, held_dz, paired_auc, pooled_auc = a.paired(*a.paired_means(held_traces))
    source = dict(basis8=Path(b8['file']), basis64=Path(b64['file']), mean=a.DIRECT/'mean_diff-direct-block16_s0.safetensors',
                  random=a.V/'random_s0.safetensors', vjp=a.V/'vjp_resid_s0.safetensors')
    # +1 is the saved rank-8 row used by the earlier TRAIN runner, not the old curve-top1 artifact (-6).
    saved_prior, prior_read = load_inputs(source['basis8'], source['mean'], source['random'])
    vjp = Vector.load(str(source['vjp']))
    assert vjp.cfg.method == 'vjp_resid' and vjp.cfg.layers == tuple(range(6,25))
    assert set(vjp.stacked) == set(vjp.cfg.layers) and not any(vjp.shared.values())
    vjp_rows = {layer: state['v'][0].clone().contiguous() for layer,state in vjp.stacked.items()}
    assert all(x.shape==(4096,) and torch.isfinite(x).all() for x in vjp_rows.values())
    one = torch.from_numpy(b8['write'][0]).float()
    assert torch.equal(one.bfloat16(), saved_prior[0])
    assert torch.equal(prior_read, torch.from_numpy(b8['read'][0]).float())
    layout = {
        'persona-plus1': ({16: one}, prior_read[None,:], 1),
        'way1-top3': ({16: torch.from_numpy(a.unit(b8['write'][ix].sum(0))).float()}, torch.from_numpy(b8['read'][ix]).float(), 1),
        'way2-k16': ({16: torch.from_numpy(way2['write']).float()}, torch.from_numpy(way2['read'][None,:]).float(), 1),
        'mean-layer16': ({16: saved_prior[1]}, None, 1),
        'vjp-all': (vjp_rows, None, 16),
        'vjp-layer16': ({16: vjp_rows[16]}, None, 1),
        'random-layer16': ({16: saved_prior[2]}, None, 1),
    }
    vector_dir = OUT / 'vectors'
    vector_dir.mkdir(exist_ok=False)
    specs = []
    for name, (writes, reads, divisor) in layout.items():
        tensors = {f'write.{layer}': vec.contiguous() for layer, vec in sorted(writes.items())}
        if reads is not None:
            tensors['read.16'] = reads.contiguous()
        path = vector_dir / f'{name}.safetensors'
        save_file(tensors, path)
        specs.append(dict(name=name, sha256=a.sha(path), file=path.name, layers=sorted(writes), divisor=divisor,
                          selected_read_unit_shift=(reads @ writes[16].bfloat16().float()).tolist() if reads is not None else None))
    manifest = dict(model=MODEL, revision=REVISION, train_sha256=digest, train_scenarios=[r['scenario'] for r in train],
                    protocols=old['protocols'], grid=old['grid'], fit_pairs=39, held_pairs=15,
                    source={name: dict(path=str(path), sha256=a.sha(path)) for name,path in source.items()},
                    way1=dict(signed_ids=a.signed(dz,3), paired_fit_dz=dz.tolist()),
                    way2=dict(k=16, condition=float(way2['condition']), half_write_cosines=half_cosines,
                              held_dz=float(held_dz), held_paired_auc=float(paired_auc), held_pooled_auc=float(pooled_auc),
                              held_lag={lag:[float(x),float(y),n] for lag,(x,y,n) in a.acorr(held_traces).items()},
                              held_lengths=[len(x) for x in held], held_first64=min(map(len,held))>=64),
                    vectors=specs)
    (vector_dir/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for stacked in (False, True):
        def row(writes):
            layers = range(6,25) if stacked else (16,)
            return np.concatenate([writes[l].bfloat16().double().numpy() if l in writes else np.zeros(4096) for l in layers])
        vecs = [row(writes) for writes,_,_ in layout.values()]
        key = 'stacked-layers' if stacked else 'layer16'
        with (OUT/f'cosines-{key}.csv').open('w') as f:
            writer = csv.writer(f)
            writer.writerow(['write', *layout])
            writer.writerows([name, *(f'{a.cosine(v,w):.9f}' for w in vecs)] for name,v in zip(layout,vecs,strict=True))
    print('FREEZE_PASS', json.dumps(dict(way1=manifest['way1'], way2=manifest['way2'], vectors=specs)), flush=True)


if __name__ == '__main__':
    main()
