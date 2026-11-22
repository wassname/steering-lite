"""Fan the dose walks out over Modal GPUs, one container per (method, seed).

Adapted from vjp-steering 7f0782a `scripts/run_modal.py`. Changes: pip pins instead of uv_sync,
flash-linear-attention in the image (Qwen3.5's linear-attention layers otherwise fall back to
slow torch code), steering-lite methods and a dev/full cohort, and outputs/bsbench on the Volume.

    modal run scripts/bsbench/run_modal.py::smoke
    modal run scripts/bsbench/run_modal.py --cohort dev --methods mean_diff,pca --seeds 0
    modal volume get --force steering-lite-bsbench-v3 bsbench outputs/
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/repo")  # container copy is /root/run_modal.py

image = (
    modal.Image.debian_slim(python_version="3.13")
    .uv_pip_install(
        "torch==2.11.0", "transformers==5.12.1", "accelerate==1.13.0", "safetensors==0.7.0",
        "einops==0.8.2", "jaxtyping==0.3.9", "beartype==0.22.9", "loguru==0.7.3", "tabulate==0.10.0",
        "tqdm==4.67.3", "numpy==2.4.4", "flash-linear-attention==0.5.2", "fla-core==0.5.2", "tyro==1.0.16",
    )
    .env({"PYTHONUNBUFFERED": "1", "HF_HOME": "/cache/hf", "PYTHONPATH": "/repo/src"})
    .add_local_dir(REPO / "src", "/repo/src")
    .add_local_dir(REPO / "scripts", "/repo/scripts")
    .add_local_dir(REPO / "data", "/repo/data")
)
app = modal.App("steering-lite-bsbench-v3", image=image)
cache = modal.Volume.from_name("steering-lite-bsbench-v3", create_if_missing=True)


@app.function(volumes={"/cache": cache}, timeout=6 * 60 * 60)  # GPU comes from the walk's preset (config.py), set at spawn
def run(argv: list[str], model: str, revision: str | None = None) -> str:
    """One walk of scripts/bsbench/walk.py; outputs/bsbench and outputs/bsbench-smoke live on the Volume."""
    from huggingface_hub import snapshot_download

    Path("/cache/bsbench").mkdir(parents=True, exist_ok=True)
    Path("/cache/bsbench-smoke").mkdir(parents=True, exist_ok=True)
    Path("/repo/outputs").mkdir(exist_ok=True)
    for name in ("bsbench", "bsbench-smoke"):
        if not Path(f"/repo/outputs/{name}").exists():
            os.symlink(f"/cache/{name}", f"/repo/outputs/{name}")
    if "--projection-basis" in argv:
        index = argv.index("--projection-basis") + 1
        argv[index] = str(Path("/cache/projection_bases") / Path(argv[index]).name)
        assert Path(argv[index]).is_file(), argv[index]
    snapshot_download(model, revision=revision)
    cache.commit()
    try:
        subprocess.run([sys.executable, "scripts/bsbench/walk.py", *argv], cwd="/repo", check=True)
    finally:
        cache.commit()
    return " ".join(argv)


def cached_on_volume(argv: list[str]) -> bool:
    """Read the walk certificate from the Volume before spawning, so a finished walk starts no GPU container."""
    sys.path.insert(0, str(REPO / "scripts/bsbench"))
    import walk  # local import: needs the repo venv (torch, transformers)

    args = walk.parse_args(argv)
    walk.configure(args)
    if args.smoke or args.probe or args.text_replay:
        return False
    if args.profile or args.vjp_check or args.vjp_split:
        try:
            b"".join(cache.read_file(str(walk.model_dir(args.model).relative_to(walk.OUT.parent) / walk.mode_output(args))))
            return True
        except FileNotFoundError:
            return False
    path = walk.model_dir(args.model).relative_to(walk.OUT.parent) / "walks" / f"{args.name}_s{args.seed}_{args.cohort}.json"
    try:
        certificate = json.loads(b"".join(cache.read_file(str(path))))
    except FileNotFoundError:
        return False
    return walk.walk_done(certificate, args)


@app.local_entrypoint()
def main(methods: str = "mean_diff,pca,vjp_resid", seeds: str = "0", cohort: str = "dev", extra: str = "", timeout_seconds: int = 21600):
    if seeds == "auto":
        assert methods == "random", "auto seeds is the cohort's random-reference schedule"
        sys.path.insert(0, str(REPO / "scripts/bsbench"))
        from data import RANDOM_SEEDS
        seeds = ",".join(map(str, RANDOM_SEEDS[cohort]))
    jobs = [(method, seed) for seed in seeds.split(",") for method in methods.split(",")]
    argvs = {job: [job[0], "--seed", job[1], "--cohort", cohort, *extra.split()] for job in jobs}
    todo = [job for job in jobs if not cached_on_volume(argvs[job])]
    for method, seed in sorted(set(jobs) - set(todo)):
        print(f"WALK_CACHED_LOCAL\t{method}\ts{seed}\tcohort={cohort} (certificate COMPLETE on the Volume; no container started)")
    sys.path.insert(0, str(REPO / "scripts/bsbench"))
    import walk
    presets = {job: walk.parse_args(argvs[job]) for job in todo}
    for job, args in presets.items():
        if args.projection_basis is not None:
            assert cache.listdir(f"projection_bases/{args.projection_basis.name}"), args.projection_basis
        print(f"PRESET\t{job[0]}\ts{job[1]}\t{args.preset} model={args.model} gpu={args.gpu} batch={args.batch_size} timeout={timeout_seconds}s")
    handles = {job: run.with_options(gpu=presets[job].gpu, timeout=timeout_seconds).spawn(
        argvs[job], presets[job].model, presets[job].revision) for job in todo}
    failed = []
    for (method, seed), handle in handles.items():
        try:
            print(f"DONE\t{method}\ts{seed}\t{handle.get()}")
        except Exception as error:  # collect, so one dead walk does not hide the others; raise at the end
            print(f"FAILED\t{method}\ts{seed}\t{error!r}")
            failed.append(f"{method} s{seed}")
    if failed:
        raise SystemExit(f"{len(failed)} of {len(handles)} walks FAILED: {', '.join(failed)}")


@app.local_entrypoint()
def slow_stage1(raw_basis: str, pca_basis: str, revision: str, dry_run: bool = False, only: str = "all"):
    """Six bounded calls: four replay probes first, two standard dev walks."""
    sys.path.insert(0, str(REPO / "scripts/bsbench"))
    import walk

    common = ["--preset", "qwen3.5-9b", "--revision", revision]
    modes = lambda tag, k, basis: ["slow_mode", "--layers", "16", "--tag", tag, "--projection-k", str(k), "--projection-basis", basis]
    top1 = modes("direct-raw-top1-b16", 1, raw_basis)
    jobs = [
        (["mean_diff", "--tag", "direct-replay"], 1100, "replay"),
        (top1, 1100, "replay"),
        (modes("direct-pca1-b16", 1, pca_basis), 1100, "replay"),
        (["random", "--layers", "16", "--tag", "direct-replay-b16"], 1100, "replay"),
        (top1, 1650, "walk"),
        (modes("direct-raw-top3-b16", 3, raw_basis), 1650, "walk"),
    ]
    assert only in ("all", "replay", "walk"), only
    handles = []
    for spec, ceiling, phase in jobs:
        if only not in ("all", phase):
            continue
        argv = spec + common + (["--text-replay"] if phase == "replay" else ["--controls", "--pairs", "bsbench_v1"])
        if phase == "walk" and not dry_run:
            for folder in ("answers", "answers_controls"):
                assert cache.listdir(f"bsbench/Qwen--Qwen3.5-9B-g2351502a/{folder}/bare/bare.jsonl"), folder
        # Keep probe and benchmark extraction paths separate across concurrent containers. — PI/OpenAI
        if spec is top1 and phase == "replay":
            argv[argv.index("--tag") + 1] += "-replay"
        args = walk.parse_args(argv)
        print(f"STAGE1 {phase} {args.name} timeout={ceiling}s argv={argv}", flush=True)
        if not dry_run and args.projection_basis is not None:
            assert cache.listdir(f"projection_bases/{args.projection_basis.name}"), args.projection_basis
        if not dry_run and not cached_on_volume(argv):
            handles.append((phase, args.name, run.with_options(gpu=args.gpu, cpu=2.0, memory=16384, timeout=ceiling).spawn(argv, args.model, revision)))
    errors = []
    for phase, name, handle in handles:
        try:
            handle.get()
            print(f"STAGE1_DONE {phase} {name}", flush=True)
        except Exception as exc:
            errors.append(name)
            print(f"STAGE1_FAILED {phase} {name}: {exc!r}", flush=True)
    if errors:
        raise SystemExit(f"Stage 1 had {len(errors)} failed calls")


@app.function(gpu="A100-40GB", cpu=2.0, memory=16384, timeout=1300, volumes={"/cache": cache})
def matched_replay(revision: str):
    """Add one matched-block walk and re-read the existing four replies per sign."""
    from huggingface_hub import snapshot_download
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/repo/scripts/bsbench")
    import walk
    from projections.text_replay import PROBE_INDICES, measure_blocks, natural_replies, probe
    from steering_lite import Vector
    from time import monotonic

    started = monotonic()
    model_id = "Qwen/Qwen3.5-9B"
    model_path = snapshot_download(model_id, revision=revision, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    root = Path("/cache/bsbench/Qwen--Qwen3.5-9B-g1f092bc2")
    Path("/repo/outputs").mkdir(exist_ok=True)
    Path("/repo/outputs/bsbench").symlink_to("/cache/bsbench", target_is_directory=True)
    rows = walk.read_cohort("dev")
    methods = ("mean_diff-direct-replay", "slow_mode-direct-raw-top1-b16-replay", "slow_mode-direct-pca1-b16", "random-direct-replay-b16")
    paths = {m: root / "text_replay" / f"{m}_s0.json" for m in methods}
    assert all(path.exists() for path in paths.values()), paths
    reference = json.loads(paths[methods[0]].read_text())
    natural = natural_replies(model, tokenizer, reference, [rows[i] for i in PROBE_INDICES])
    out = root / "text_replay_matched"
    out.mkdir(exist_ok=True)
    receipt = {"revision": revision, "natural": natural, "methods": {}}

    def record(method, vector, report):
        assert report["scenarios"] == reference["scenarios"] and report["bare"] == reference["bare"]
        receipt["methods"][method] = {"layers": report["layers"], "sides": measure_blocks(model, vector, report, natural),
                                       "breaks": {side: entry["break_dose"] for side, entry in report["sides"].items()}}
        receipt["elapsed_s"] = monotonic() - started
        (out / "block16_and_controls.json").write_text(json.dumps(receipt) + "\n")
        cache.commit()

    for method, path in paths.items():
        vector = Vector.load(str(root / "vectors" / f"{method}_s0.safetensors"))
        record(method, vector, json.loads(path.read_text()))
    tagged = "mean_diff-direct-replay-b16"
    args = walk.parse_args(["mean_diff", "--tag", "direct-replay-b16", "--layers", "16", "--preset", "qwen3.5-9b", "--revision", revision, "--text-replay"])
    walk.configure(args)
    vector = walk.extract_vector(args, model, tokenizer, (16,))
    path = root / "text_replay" / f"{tagged}_s0.json"
    probe(args, model, tokenizer, vector, rows, path, started)
    record(tagged, vector, json.loads(path.read_text()))
    print("MATCHED_REPLAY_COMPLETE", flush=True)


@app.local_entrypoint()
def slow_replay_matched(revision: str):
    matched_replay.remote(revision)


@app.local_entrypoint()
def smoke():
    """Same image, mounts and Volume as the real fan-out, real Qwen3.5-4B, 8-token answers, 2 rungs."""
    sys.path.insert(0, str(REPO / "scripts/bsbench"))
    from config import PRESETS
    preset = PRESETS["qwen3.5-4b"]
    for method in ("vjp_value", "mean_diff"):
        print(run.with_options(gpu=preset.gpu).remote(f"{method} --seed 0 --cohort dev --smoke --n-pairs 8 --max-rungs 2".split(), preset.model))
