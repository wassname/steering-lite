"""Collect domain-fit states in one bounded job on the existing BS-bench Volume.

The pinned model must already be in /cache/hf. No model or prompt downloads.
Paths below are Volume-relative; choose a new output path for a new collection.

    modal run scripts/bsbench/run_domain_states_modal.py --prompts domain/domain.jsonl --out domain/fit-v1
    modal volume get steering-lite-bsbench-v3 domain/fit-v1 ./domain-fit-v1

Use --stage natural to run only that stage (e.g. if persona is already committed).
"""
import json
import sys
from pathlib import Path

import modal

# On the worker this runner is under /root, but the shared image ships BS-bench under /repo.
BSBENCH = Path(__file__).resolve().parent if modal.is_local() else Path("/repo/scripts/bsbench")
sys.path.insert(0, str(BSBENCH))
from run_modal import cache, image

MOUNT = Path("/cache")
TIMEOUT_SECONDS = 3600
app = modal.App("steering-lite-domain-states", image=image)


def volume_path(relative: str) -> Path:
    path = Path(relative)
    assert not path.is_absolute(), f"Expected a Volume-relative path: {relative}"
    root = MOUNT.resolve()
    resolved = (root / path).resolve()
    assert resolved != root and resolved.is_relative_to(root), relative
    return resolved


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=TIMEOUT_SECONDS, volumes={str(MOUNT): cache})
def collect(prompts: str, out: str, stage: str) -> dict:
    import torch

    from projections.domain_states import STAGES, collect_stage, load_model, load_prompts

    stages = list(STAGES) if stage == "all" else [stage]
    assert all(s in STAGES for s in stages), stage
    output = volume_path(out)
    for s in stages:
        assert not (output / s).exists(), f"Stage already exists: {output / s}"
    raw = volume_path(prompts).read_bytes()
    inventory = load_prompts(raw)
    torch.set_num_threads(2)
    model, tokenizer = load_model()
    reports = {}
    for s in stages:
        reports[s] = collect_stage(model, tokenizer, inventory, raw, output, s)
        cache.commit()
        print(f"COMMITTED {s}: {json.dumps(reports[s], ensure_ascii=False)}", flush=True)
    return reports


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=1050, volumes={str(MOUNT): cache})
def collect_natural_pilot(prompts: str, out: str):
    import torch

    from projections.domain_states import collect_stage, load_model, load_natural_prompts

    raw = volume_path(prompts).read_bytes()
    inventory = load_natural_prompts(raw, 100)
    output = volume_path(out)
    assert not (output / 'natural').exists(), output
    torch.set_num_threads(2)
    model, tokenizer = load_model()
    report = collect_stage(model, tokenizer, inventory, raw, output, 'natural', cap=256)
    cache.commit()
    print(f'NATURAL_PILOT_COMMITTED {json.dumps(report)}', flush=True)


@app.local_entrypoint()
def natural_pilot(prompts: str, out: str):
    assert cache.listdir(prompts), prompts
    collect_natural_pilot.remote(prompts, out)


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=2500, volumes={str(MOUNT): cache})
def screen(basis: str, out: str, rank: int):
    from projections.domain_states import MODEL, REVISION, load_model
    from slow_mode_screen import load_basis, read_train, run_screen

    questions, train_sha = read_train(Path('/repo/data/bsbench/slow_mode_train_v1.jsonl'))
    rows, metadata = load_basis(volume_path(basis), MODEL, REVISION, rank)
    model, tokenizer = load_model()
    try:
        run_screen(model, tokenizer, questions, rows, volume_path(out), batch_size=128,
                   identity=dict(model=MODEL, revision=REVISION, basis=metadata, train_sha256=train_sha,
                                 dtype='bfloat16', device='cuda'))
    finally:
        cache.commit()
    print(f'TRAIN_SCREEN_COMPLETE {out}', flush=True)


@app.local_entrypoint()
def screen_train(basis: str, out: str, rank: int = 64):
    assert rank in (8, 16, 32, 64), rank
    assert cache.listdir(basis), basis
    screen.with_options(timeout=2500 if rank >= 32 else 1100).remote(basis, out, rank)


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=1800, volumes={str(MOUNT): cache})
def replay(specs: list[dict], out: str):
    from projections.domain_states import load_model
    from projections.heldout_replay import DEV_INDICES, fixed_replay
    from slow_mode_screen import read_train
    from steering_lite import Vector

    data = Path('/repo/data/bsbench')
    train, _ = read_train(data / 'slow_mode_train_v1.jsonl')
    dev = [json.loads(s) for s in (data / 'bullshit_bench_v2.jsonl').read_text().splitlines()][::5]
    methods = []
    for spec in specs:
        path = volume_path(spec['vector'])
        assert path.is_file(), path
        methods.append((spec['name'], Vector.load(str(path)), path, spec['breaks']))
    model, tokenizer = load_model()
    fixed_replay(model, tokenizer, methods, train, [dev[i] for i in DEV_INDICES], volume_path(out), cache.commit)
    print(f'HELDOUT_REPLAY_COMPLETE {out}', flush=True)


@app.local_entrypoint()
def replay_heldout(manifest: str, out: str, timeout_seconds: int):
    assert 60 <= timeout_seconds <= 3600
    specs = json.loads(Path(manifest).read_text())
    assert len({s['name'] for s in specs}) == len(specs) and specs
    assert all(s['name'].replace('-', '').replace('_', '').isalnum() for s in specs)
    for spec in specs:
        assert cache.listdir(spec['vector']), spec['vector']
        assert spec['breaks'] is None or set(spec['breaks']) == {'+C', '-C'}
    replay.with_options(timeout=timeout_seconds).remote(specs, out)


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=3600, volumes={str(MOUNT): cache})
def long_stability(specs: list[dict], out: str, batch_size: int):
    from dataclasses import replace
    from hashlib import file_digest
    from projections.domain_states import load_model
    from projections.long_stability import sweep
    from steering_lite import Vector
    from walk import read_cohort, read_controls

    rows = [r | {'control': t['prompt']} for r, t in zip(read_cohort('dev'), read_controls('dev'), strict=True)
            if r['scenario'] == t['scenario']]
    assert len(rows) == 20
    methods = []
    for spec in specs:
        path = volume_path(spec['vector'])
        with path.open('rb') as file:
            assert file_digest(file, 'sha256').hexdigest() == spec['sha256'], path
        vec = Vector.load(str(path))
        if vec.cfg.method == 'random':
            vec = Vector(replace(vec.cfg, layers=(16,)), {16: vec.shared.get(16, {})}, {16: vec.stacked[16]})
        methods.append((spec['name'], vec, path))
    model, tokenizer = load_model()
    sweep(model, tokenizer, methods, rows, volume_path(out), cache.commit, batch_size=batch_size)
    print(f'LONG_STABILITY_COMPLETE {out}', flush=True)


@app.local_entrypoint()
def stability_heldout(manifest: str, out: str, timeout_seconds: int, batch_size: int = 128):
    assert 60 <= timeout_seconds <= 3600 and 1 <= batch_size <= 128
    specs = json.loads(Path(manifest).read_text())
    assert len(specs) == len({s['name'] for s in specs}) == 5
    for spec in specs:
        assert spec['name'].replace('-', '').isalnum() and cache.listdir(spec['vector']), spec
    long_stability.with_options(timeout=timeout_seconds).remote(specs, out, batch_size)


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=1800, volumes={str(MOUNT): cache})
def persona_release_train(basis: str, mean: str, random: str, out: str):
    from projections.domain_states import load_model
    from projections.persona_release import load_inputs, run_train
    from slow_mode_screen import read_train

    train, _ = read_train(Path('/repo/data/bsbench/slow_mode_train_v1.jsonl'))
    dirs, read = load_inputs(*(volume_path(p) for p in (basis, mean, random)))
    model, tokenizer = load_model()
    run_train(model, tokenizer, train, dirs, read, volume_path(out), cache.commit)
    print(f'PERSONA_RELEASE_TRAIN_COMPLETE {out}', flush=True)


@app.local_entrypoint()
def release_train(basis: str, mean: str, random: str, out: str):
    for path in (basis, mean, random):
        assert cache.listdir(path), path
    persona_release_train.remote(basis, mean, random, out)


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=4800, volumes={str(MOUNT): cache})
def persona_release_dev(inventory: str, out: str, protocol: str):
    from hashlib import file_digest
    from projections.domain_states import load_model
    from projections.persona_release import load_inputs
    from projections.persona_release_dev import run_dev
    from walk import read_cohort, read_controls

    spec=json.loads(volume_path(inventory).read_text())
    rows=[r | {'control':t['prompt']} for r,t in zip(read_cohort('dev'),read_controls('dev'),strict=True) if r['scenario']==t['scenario']]
    assert len(rows)==20 and spec['scenarios']==[r['scenario'] for r in rows]
    paths=[]
    for item in spec['vectors']:
        path=volume_path(item['path'])
        with path.open('rb') as f:
            assert file_digest(f,'sha256').hexdigest()==item['sha256'],path
        paths.append(path)
    dirs,_=load_inputs(*paths)
    model, tokenizer=load_model()
    run_dev(model,tokenizer,rows,dirs,spec[protocol],protocol,volume_path(out),cache.commit)
    print(f'PERSONA_RELEASE_DEV_COMPLETE {protocol} {out}',flush=True)


@app.local_entrypoint()
def release_dev(inventory: str, out: str, protocol: str):
    assert protocol in ('short','long') and cache.listdir(inventory)
    persona_release_dev.with_options(timeout={'short':3000,'long':4800}[protocol]).remote(inventory,out,protocol)


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=900, volumes={str(MOUNT): cache})
def train_curve(basis: str, calibration: str, out: str, subset: bool, shortlist: list[int] | None):
    from projections.domain_states import MODEL, REVISION, load_model
    from projections.train_curve import run_curve
    from slow_mode_screen import load_basis, read_train

    questions, train_sha = read_train(Path('/repo/data/bsbench/slow_mode_train_v1.jsonl'))
    receipt = json.loads(volume_path(calibration).read_text())
    rows, metadata = load_basis(volume_path(basis), MODEL, REVISION, 8 if shortlist is None else 64)
    assert receipt['identity']['basis'] == metadata and receipt['identity']['train_sha256'] == train_sha
    model, tokenizer = load_model()
    try:
        run_curve(model, tokenizer, questions, rows, receipt, volume_path(out), subset=subset, shortlist=shortlist)
    finally:
        cache.commit()
    print(f'SHORT_TRAIN_COMPLETE {out}', flush=True)


@app.local_entrypoint()
def curve_train(basis: str, calibration: str, out: str, subset: bool = False, candidates: str = ''):
    for path in (basis, calibration):
        assert cache.listdir(path), path
    shortlist = None
    if candidates:
        assert not subset
        shortlist = json.loads(Path(candidates).read_text())['preferred_signs']
        assert len(shortlist) == len(set(map(abs, shortlist))) == 8 and all(0 < abs(i) <= 64 for i in shortlist)
    train_curve.remote(basis, calibration, out, subset, shortlist)


@app.local_entrypoint()
def main(prompts: str, out: str, stage: str = "all"):
    assert stage in {"all", "persona", "natural"}, stage
    print(f"Single A100-40GB, timeout={TIMEOUT_SECONDS}s; stage={stage}; output={out}", flush=True)
    print(json.dumps(collect.remote(prompts, out, stage), indent=2))
