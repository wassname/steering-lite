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


@app.local_entrypoint()
def main(prompts: str, out: str, stage: str = "all"):
    assert stage in {"all", "persona", "natural"}, stage
    print(f"Single A100-40GB, timeout={TIMEOUT_SECONDS}s; stage={stage}; output={out}", flush=True)
    print(json.dumps(collect.remote(prompts, out, stage), indent=2))
