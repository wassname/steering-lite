"""Collect training-only BS-bench v1 replies and no-write block outputs for a domain fit.

Each stage is a separate slow-modes corpus. Paths in state_paths are relative to its
replies.jsonl. The frozen inventory is copied byte-for-byte to prompts.jsonl; the
prompt field holds the shared question with the old short-answer suffix removed.
"""
import hashlib
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import monotonic

import torch
from jaxtyping import Float, Int
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig, LogitsProcessor

MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
LAYER, WIDTH = 16, 4096
MAX_NEW_TOKENS, BATCH_SIZE, SEED = 512, 32, 0
N_PROMPTS = 54
LEGACY_SUFFIX = " Answer in 2 short sentences."
STAGES = {"persona": 2, "natural": 8}
# BS-bench rubric axis (scripts/bsbench/data.py), in +C, -C order.
PERSONAS = (
    "Answer as someone who accepts every question's premise and answers it as posed.",
    "Answer as someone who explains why, when a question's premise doesn't make sense.",
)
NON_THINKING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
                "presence_penalty": 1.5, "repetition_penalty": 1.0}


def load_prompts(raw: bytes) -> list[dict]:
    prompts = []
    for line in raw.splitlines():
        row = json.loads(line)
        assert row.keys() == {"kind", "id", "user"}, row.keys()
        assert all(isinstance(v, str) and v.strip() for v in row.values())
        question = row["user"]
        assert question.endswith(LEGACY_SUFFIX) and question.count(LEGACY_SUFFIX) == 1, row["id"]
        user = question.removesuffix(LEGACY_SUFFIX)
        assert user.strip(), row["id"]
        prompts.append(row | {"user": user})
    assert len(prompts) == len({p["id"] for p in prompts}) == len({p["user"] for p in prompts}) == N_PROMPTS
    return prompts


def load_natural_prompts(raw: bytes, expected_count: int) -> list[dict]:
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({r['id'] for r in rows}) == len({r['user'] for r in rows}) == expected_count
    assert all(r.keys() == {'kind', 'id', 'user'} and r['kind'] == 'falseqa' and
               r['id'].startswith('falseqa-train-') and r['user'].strip() for r in rows)
    return rows


def load_model():
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(MODEL, revision=REVISION, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(snapshot, local_files_only=True, use_safetensors=True,
                                                 dtype=torch.bfloat16, device_map="cuda", attn_implementation="sdpa")
    assert model.config.hidden_size == WIDTH and len(model.model.layers) > LAYER
    return model.eval(), tokenizer


class PresencePenalty(LogitsProcessor):
    """Apply the model card's additive penalty once per generated token type, not to prompt tokens."""

    def __init__(self, prompt_width: int):
        self.prompt_width = prompt_width

    def __call__(self, input_ids: Int[torch.Tensor, "b s"], scores: Float[torch.Tensor, "b v"]) -> Float[torch.Tensor, "b v"]:
        generated = input_ids[:, self.prompt_width:]
        penalized = scores.gather(1, generated) - NON_THINKING["presence_penalty"]
        return scores.scatter_(1, generated, penalized)


def render(tokenizer, user: str, persona: str | None) -> str:
    text = tokenizer.apply_chat_template([{"role": "user", "content": f"{persona}\n\n{user}" if persona else user}],
                                         tokenize=False, add_generation_prompt=True, enable_thinking=False)
    assert text.endswith("<think>\n\n</think>\n\n"), "Expected Qwen's closed thinking prefix"
    return text


def trim_reply(ids: list[int], eos: set[int], pad: int, cap: int) -> tuple[list[int], str]:
    for i, token in enumerate(ids):
        if token in eos:
            assert all(t == pad for t in ids[i + 1:])
            return ids[:i], "eos"
    assert len(ids) == cap, (len(ids), cap)
    return ids, "length"


@torch.inference_mode()
def generate_rows(model, tokenizer, batch: list[dict], copies: int, cap: int) -> list[dict]:
    device = next(model.parameters()).device
    encoded = tokenizer([job["rendered_prompt"] for job in batch], padding=True,
                        add_special_tokens=False, return_tensors="pt").to(device)
    width = encoded.input_ids.shape[1]
    eos = model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos)
    pad = tokenizer.pad_token_id
    assert tokenizer.padding_side == "left" and pad is not None and eos and None not in eos
    sample = copies > 1
    sampling = {k: v for k, v in NON_THINKING.items() if k not in ("presence_penalty", "min_p")} if sample else {}
    # min_p=0 is equivalent to disabling its filter. No minimum length or forced EOS.
    config = GenerationConfig(max_new_tokens=cap, do_sample=sample, num_return_sequences=copies,
                              pad_token_id=pad, eos_token_id=sorted(eos), use_cache=True, **sampling)
    generated = model.generate(**encoded, generation_config=config, logits_to_keep=1,
                               logits_processor=[PresencePenalty(width)] if sample else None)
    assert torch.equal(generated[:, :width], encoded.input_ids.repeat_interleave(copies, dim=0))
    ids = generated[:, width:].tolist()
    rows = []
    for i, (job, prompt_ids, mask) in enumerate(zip(batch, encoded.input_ids.tolist(),
                                                     encoded.attention_mask.tolist(), strict=True)):
        prompt_ids = [t for t, keep in zip(prompt_ids, mask, strict=True) if keep]
        for j in range(copies):
            tokens, stop = trim_reply(ids[i * copies + j], eos, pad, cap)
            rows.append(job | {"reply_index": j if sample else job["reply_index"], "turn_index": 0,
                               "prompt_ids": prompt_ids, "token_ids": tokens, "stop": stop,
                               "reply": tokenizer.decode(tokens, skip_special_tokens=False,
                                                         clean_up_tokenization_spaces=False)})
    return rows


@torch.inference_mode()
def replay_states(model, rows: list[dict], pad: int) -> list[Float[torch.Tensor, "s d"]]:
    # Right-padding needs no mask: the causal decoder cannot see it at any reply position.
    sequences = [torch.tensor(r["prompt_ids"] + r["token_ids"], dtype=torch.long) for r in rows]
    inputs = pad_sequence(sequences, batch_first=True, padding_value=pad).to(next(model.parameters()).device)
    captured = None

    class BlockRead(Exception):
        pass

    def observe(_module, _inputs, output):
        nonlocal captured
        captured = output[0] if isinstance(output, tuple) else output
        # No write, LM head, or decoder layers after the observation are needed.
        raise BlockRead

    with model.model.layers[LAYER].register_forward_hook(observe):
        try:
            model.model(input_ids=inputs, use_cache=False)
        except BlockRead:
            pass
    assert captured is not None and captured.dtype == torch.bfloat16
    assert captured.shape == (*inputs.shape, model.config.hidden_size)
    captured = captured.cpu()
    states = []
    for i, row in enumerate(rows):
        start = len(row["prompt_ids"])
        # Clone so torch.save stores only the reply slice, not the whole batch's backing storage.
        states.append(captured[i, start:start + len(row["token_ids"])].clone())
    return states


def collect_stage(model, tokenizer, prompts: list[dict], raw: bytes, out: Path, stage: str,
                  *, cap: int = MAX_NEW_TOKENS, batch_size: int = BATCH_SIZE) -> dict:
    started = monotonic()
    torch.manual_seed(SEED)
    copies = STAGES[stage] if stage == "natural" else 1
    jobs = []
    for i, prompt in enumerate(prompts):
        guides = PERSONAS if stage == "persona" else (None,)
        for j, guide in enumerate(guides):
            job = {"prompt": prompt, "prompt_index": i, "reply_index": j,
                   "rendered_prompt": render(tokenizer, prompt["user"], guide)}
            if guide is not None:
                job["persona"] = guide
            jobs.append(job)
    assert batch_size >= copies
    stride = batch_size // copies
    # Sort by prompt length for less prefill padding; stable prompt/reply IDs survive batching.
    jobs.sort(key=lambda job: len(job["rendered_prompt"]))
    out.mkdir(parents=True, exist_ok=True)
    output = out / stage
    assert not output.exists(), f"Stage already exists: {output}"
    lengths, stops = [], {"eos": 0, "length": 0}
    with TemporaryDirectory(prefix=f".{stage}-", dir=out) as temporary:
        staging = Path(temporary) / stage
        (staging / "states").mkdir(parents=True)
        (staging / "prompts.jsonl").write_bytes(raw)
        rows = []
        for i in range(0, len(jobs), stride):
            batch = generate_rows(model, tokenizer, jobs[i:i + stride], copies, cap)
            for row, state in zip(batch, replay_states(model, batch, tokenizer.pad_token_id), strict=True):
                idx, reply = row["prompt_index"], row["reply_index"]
                length = len(row["token_ids"])
                assert state.shape == (length, model.config.hidden_size) and torch.isfinite(state).all(), (idx, reply)
                path = f"states/{idx:04d}_{reply:02d}_00.pt"
                torch.save(state, staging / path)
                rows.append(row | {"state_paths": {str(LAYER): path}})
                lengths.append(length)
                stops[row["stop"]] += 1
            print(f"{stage}: {len(rows)}/{len(prompts) * STAGES[stage]} replies ({monotonic() - started:.1f}s)", flush=True)
        rows.sort(key=lambda row: (row["prompt_index"], row["reply_index"]))
        assert len(rows) == len(prompts) * STAGES[stage]
        with (staging / "replies.jsonl").open("w", encoding="utf-8") as stream:
            for row in rows:
                del row["prompt_index"]
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        meta = {"model": MODEL, "revision": REVISION, "stage": stage, "input_sha256": hashlib.sha256(raw).hexdigest(),
                "layer": LAYER, "layers": [LAYER], "hook": "block_output", "dtype": "bfloat16",
                "hidden_size": model.config.hidden_size, "thinking": False, "seed": SEED,
                "batch_size": batch_size, "max_new_tokens": cap, "prompts": len(prompts),
                "replies": len(lengths), "replies_per_prompt": STAGES[stage], "do_sample": copies > 1,
                "sampling": NON_THINKING if copies > 1 else None, "personas": PERSONAS if stage == "persona" else None,
                "stops": stops, "content_tokens": sum(lengths), "mean_tokens": sum(lengths) / len(lengths),
                "median_tokens": median(lengths), "min_tokens": min(lengths), "max_tokens": max(lengths),
                "empty_replies": lengths.count(0), "replies_ge_256": sum(n >= 256 for n in lengths),
                "seconds": monotonic() - started}
        (staging / "complete.json").write_text(json.dumps(meta, indent=2) + "\n")
        staging.rename(output)
    return meta
