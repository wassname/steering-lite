"""Offline CPU smoke of the domain collector using the pinned tokenizer and a tiny Qwen3.5."""
import json
from pathlib import Path

import pytest
import torch


def test_domain_collection(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / 'scripts/bsbench'))
    from projections import domain_states as ds

    try:
        snapshot = snapshot_download(ds.MODEL, revision=ds.REVISION, local_files_only=True)
    except LocalEntryNotFoundError:
        pytest.skip("Pinned Qwen3.5 tokenizer is not in the local cache")
    tok = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, padding_side="left")
    cfg = Qwen3_5TextConfig(vocab_size=len(tok), hidden_size=16, intermediate_size=32,
                            num_hidden_layers=ds.LAYER + 2, num_attention_heads=2, num_key_value_heads=1,
                            head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
                            linear_num_key_heads=1, linear_num_value_heads=2,
                            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(cfg).eval().to(dtype=torch.bfloat16)
    model.generation_config.eos_token_id = [tok.pad_token_id]  # Checkpoint EOS need not equal the tokenizer EOS.
    raw = "".join(json.dumps({"kind": "smoke", "id": f"smoke-{i}",
                              "user": f"Why is {'a small ' if i % 2 else ''}moon {i} made of paper?" + ds.LEGACY_SUFFIX}) + "\n"
                  for i in range(ds.N_PROMPTS)).encode()
    prompts = ds.load_prompts(raw)[:2]
    assert ds.trim_reply([9, tok.eos_token_id, tok.pad_token_id], {tok.eos_token_id}, tok.pad_token_id, 4) == ([9], "eos")
    scores = ds.PresencePenalty(1)(torch.tensor([[0, 1, 1]]), torch.zeros(1, 3))
    torch.testing.assert_close(scores, torch.tensor([[0., -1.5, 0.]]))
    for stage, copies in ds.STAGES.items():
        meta = ds.collect_stage(model, tok, prompts, raw, tmp_path, stage, cap=4, batch_size=16)
        out = tmp_path / stage
        assert (out / "prompts.jsonl").read_bytes() == raw
        rows = [json.loads(line) for line in (out / "replies.jsonl").read_text().splitlines()]
        assert meta["replies"] == len(rows) == len(prompts) * copies
        assert sum(meta["stops"].values()) == len(rows) and meta["max_tokens"] <= 4
        assert meta["replies_ge_256"] == 0
        for i, row in enumerate(rows):
            prompt, reply_index = prompts[i // copies], i % copies
            assert row["prompt"] == prompt and row["reply_index"] == reply_index and row["turn_index"] == 0
            assert ds.LEGACY_SUFFIX not in row["rendered_prompt"]
            assert tok(row["rendered_prompt"], add_special_tokens=False).input_ids == row["prompt_ids"]
            if stage == "persona":
                assert ds.PERSONAS[reply_index] == row["persona"] and row["persona"] in row["rendered_prompt"]
            else:
                assert "persona" not in row and all(p not in row["rendered_prompt"] for p in ds.PERSONAS)
            state = torch.load(out / row["state_paths"][str(ds.LAYER)], weights_only=True)
            assert state.dtype == torch.bfloat16 and state.shape == (len(row["token_ids"]), cfg.hidden_size)
            assert state.untyped_storage().nbytes() == state.numel() * state.element_size()
            assert row["reply"] == tok.decode(row["token_ids"], clean_up_tokenization_spaces=False)
            # Independent unpadded forward, without early exit, confirms reply positions and the no-write read.
            if i == 0:
                seen = []
                with (torch.inference_mode(),
                      model.model.layers[ds.LAYER].register_forward_hook(lambda _m, _i, output: seen.append(output))):
                    model.model(input_ids=torch.tensor([row["prompt_ids"] + row["token_ids"]]), use_cache=False)
                expected = seen[0][0, len(row["prompt_ids"]):]
                assert expected.numel() > 0
                torch.testing.assert_close(state, expected, atol=0.002, rtol=0.02)
