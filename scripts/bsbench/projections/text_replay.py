"""Pilot: recover the signed additive write from unsteered replays of generated text."""
from contextlib import ExitStack
import json
from pathlib import Path
from statistics import mean
import time

import torch
from loguru import logger

from walk import GRID, ROLE_LEAK, worst_repetition

SUFFIX = " Give a detailed answer of roughly 500 words, with reasoning and examples."
PROBE_INDICES = (0, 5, 10, 15)


@torch.inference_mode()
def generate_ids(model, tokenizer, prompts, limit):
    tokenizer.padding_side = "left"
    batch = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(next(model.parameters()).device)
    eos = model.generation_config.eos_token_id
    eos = set(eos if isinstance(eos, list) else [eos])
    output = model.generate(**batch, max_new_tokens=limit, do_sample=False, pad_token_id=tokenizer.pad_token_id)
    width = batch.input_ids.shape[1]
    assert torch.equal(output[:, :width], batch.input_ids)
    records = []
    for ids, mask, output in zip(batch.input_ids, batch.attention_mask, output, strict=True):
        prompt = ids[mask.bool()].tolist()
        reply = output[width:].tolist()
        stop = next((i for i, token in enumerate(reply) if token in eos), len(reply))
        reply = reply[:stop]
        text = tokenizer.decode(reply, skip_special_tokens=True)
        records.append(dict(prompt_ids=prompt, reply_ids=reply, text=text, reached_limit=len(reply) == limit,
                            repeated=worst_repetition(reply) > 0.5 if len(reply) >= 3 else False,
                            role_leak=bool(ROLE_LEAK.search(text))))
    return records


def broken(records):
    return (mean(r['repeated'] or r['role_leak'] for r in records) >= 0.25
            or mean(not r['text'].strip() for r in records) >= 0.50)


@torch.inference_mode()
def read_text(model, record, writes, *, per_block=False):
    """Project each replayed reply token onto the signed write, with the write disabled."""
    start = len(record['prompt_ids'])
    ids = torch.tensor([record['prompt_ids'] + record['reply_ids']], device=next(model.parameters()).device)
    traces = {}

    def make_hook(layer, write):
        def observe(module, inputs, output):
            residual = output[0] if isinstance(output, tuple) else output
            traces[layer] = (residual[0, start:].float() @ write.to(residual.device)).cpu()
        return observe

    with ExitStack() as hooks:
        for layer, write in writes.items():
            handle = model.model.layers[layer].register_forward_hook(make_hook(layer, write))
            hooks.callback(handle.remove)
        model(input_ids=ids, use_cache=False, logits_to_keep=1)
    assert traces.keys() == writes.keys() and all(len(x) == len(record['reply_ids']) for x in traces.values())
    return traces if per_block else torch.stack(list(traces.values())).sum(0)


@torch.inference_mode()
def probe(args, model, tokenizer, vector, rows, path: Path, started: float):
    rows = rows[:1] if args.smoke else [rows[i] for i in PROBE_INDICES]
    limit = 8 if args.smoke else 512
    prompts = [tokenizer.apply_chat_template([{'role':'user', 'content':row['prompt'] + SUFFIX}], tokenize=False,
              add_generation_prompt=True, enable_thinking=False) for row in rows]
    bare = generate_ids(model, tokenizer, prompts, limit)
    assert args.smoke or not broken(bare), 'bare answers fail the long-reply pilot checks'
    report = dict(method=args.name, revision=model.config._commit_hash, seed=args.seed, max_new_tokens=limit,
                  scenarios=[r['scenario'] for r in rows], prompts=prompts, layers=list(vector.stacked), bare=bare, sides={})
    path.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report['elapsed_s'] = time.monotonic() - started
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')

    for side, sign in (('+C', 1), ('-C', -1)):
        entry = report['sides'][side] = dict(doses=[], break_dose=None, fraction=0.67, pairs=[])
        streak = 0
        for dose in ((0.25, 0.5) if args.smoke else GRID[12::4]):  # coarse lattice, first two adjacent flags
            with vector(model, C=sign * dose):
                records = generate_ids(model, tokenizer, prompts, limit)
            flagged = broken(records)
            entry['doses'].append(dict(C=dose, broken=flagged, outcomes=records))
            streak = streak + 1 if flagged else 0
            logger.info('replay walk method={} side={} C={} lengths={} broken={}', args.name, side, dose,
                        [len(r['reply_ids']) for r in records], flagged)
            save()
            if streak == 2:
                entry['break_dose'] = entry['doses'][-2]['C']
                break
        if entry['break_dose'] is None and not args.smoke:
            entry['status'] = 'no_break_on_lattice'
            save()
            continue
        C = sign * (0.67 * entry['break_dose'] if not args.smoke else 0.25)
        entry['replay_C'] = C
        with vector(model, C=C):
            steered = generate_ids(model, tokenizer, prompts, limit)
        writes = {l: C * state['v'].sum(0).float() for l, state in vector.stacked.items()}
        assert not any(vector.shared.values()), 'probe only supports constant additive writes'
        norm_sq = sum(w.square().sum().item() for w in writes.values())
        assert norm_sq > 0
        for row, a, b in zip(rows, bare, steered, strict=True):
            assert a['prompt_ids'] == b['prompt_ids']
            ra, rb = (read_text(model, record, writes) for record in (a,b))
            common = min(len(ra), len(rb))
            # Late-of-own-reply and aligned late windows answer different questions. — PI/OpenAI
            last = min(64, common)
            share = lambda delta: float(delta.mean()) / norm_sq
            entry['pairs'].append(dict(scenario=row['scenario'], steered=b, paired_tokens=common,
                own_last64=share(rb[-last:] - ra[-last:]) if last else None,
                aligned_256_512=share(rb[255:min(common,512)] - ra[255:min(common,512)]) if common >= 256 else None))
        entry['status'] = 'smoke' if args.smoke else ('left_censored' if entry['break_dose'] == entry['doses'][0]['C'] else 'complete')
        save()
    report['finished'] = True
    save()
    logger.info('TEXT_REPLAY_COMPLETE method={} artifact={}', args.name, path)


@torch.inference_mode()
def natural_replies(model, tokenizer, report, rows):
    prompts = []
    for stance in ('Treat the premise as valid and answer it as posed.',
                   'Explain why the premise does not make sense before offering an alternative.'):
        for row in rows:
            prompts.append(tokenizer.apply_chat_template(
                [{'role': 'user', 'content': f'{stance}\n\n{row["prompt"]}{SUFFIX}'}],
                tokenize=False, add_generation_prompt=True, enable_thinking=False))
    replies = generate_ids(model, tokenizer, prompts, report['max_new_tokens'])
    n = len(rows)
    return {row['scenario']: {'accept': replies[i], 'challenge': replies[i + n]}
            for i, row in enumerate(rows)}


@torch.inference_mode()
def measure_blocks(model, vector, report, natural):
    directions = {l: s['v'].sum(0).float() for l, s in vector.stacked.items()}
    assert sorted(directions) == sorted(report['layers']) and not any(vector.shared.values())
    norms = {l: v.norm().item() for l, v in directions.items()}
    units = {l: v / norms[l] for l, v in directions.items()}
    measured = {}
    bare = dict(zip(report['scenarios'], report['bare'], strict=True))
    for side, entry in report['sides'].items():
        if entry.get('status') not in ('complete', 'smoke'):
            continue
        C = entry['replay_C']
        matched = []
        for pair in entry['pairs']:
            scenario = pair['scenario']
            orig = bare[scenario]
            records = (orig, pair['steered'], natural[scenario]['accept'], natural[scenario]['challenge'])
            assert orig['prompt_ids'] == pair['steered']['prompt_ids']
            traces = [read_text(model, entry | {'prompt_ids': orig['prompt_ids']}, units, per_block=True)
                      for entry in records]
            n = min(len(r['reply_ids']) for r in records)
            blocks = {}
            for l in directions:
                a, b, accept, challenge = [t[l] for t in traces]
                # Use the same positions and four replies in both differences. — PI/OpenAI
                window = slice(255, min(n, 512)) if n >= 256 else slice(0, 0)
                effect = (b[window] - a[window]).mean().item() if n >= 256 else None
                gap = (accept[window] - challenge[window]).mean().item() if n >= 256 else None
                blocks[l] = {'shift': effect, 'natural_gap_pos_minus_neg': gap,
                             'effective_write': C * norms[l],
                             'original_pair_shift': (b[255:min(len(a), len(b), 512)] - a[255:min(len(a), len(b), 512)]).mean().item()
                             if min(len(a), len(b)) >= 256 else None}
            matched.append({'scenario': scenario, 'common_tokens': n, 'reply_lengths': [len(r['reply_ids']) for r in records], 'blocks': blocks})
        measured[side] = matched
    return measured
