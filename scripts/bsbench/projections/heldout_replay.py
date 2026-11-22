"""Calibrate on four frozen TRAIN texts, then measure fixed doses on 12 dev questions. — PI/OpenAI"""
from pathlib import Path
from hashlib import file_digest
import json
from time import monotonic

from loguru import logger

from .long_protocol import BREAK_GRID, SUFFIX, broken
from .text_replay import PROBE_INDICES, generate_ids, measure_blocks, natural_replies

DEV_INDICES = tuple(i for i in range(20) if i not in PROBE_INDICES)[:12]
FRACTIONS = (0.67, 1.0)


def prompt_text(tokenizer, rows):
    return [tokenizer.apply_chat_template([{'role': 'user', 'content': row['prompt'] + SUFFIX}],
              tokenize=False, add_generation_prompt=True, enable_thinking=False) for row in rows]


def save(path: Path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False) + '\n')
    tmp.replace(path)


def fixed_replay(model, tokenizer, methods, train, dev, out: Path, checkpoint=lambda: None, *, limit=512, grid=BREAK_GRID):
    assert len(train) == 4 and len(dev) == 12
    assert set(r['scenario'] for r in train).isdisjoint(r['scenario'] for r in dev)
    out.mkdir(parents=True, exist_ok=True)
    train_prompts = prompt_text(tokenizer, train)
    dev_prompts = prompt_text(tokenizer, dev)
    refs = out / 'references.json'
    if refs.exists():
        reference = json.loads(refs.read_text())
        assert reference['train'] == train and reference['dev'] == dev and reference['max_new_tokens'] == limit
    else:
        reference = dict(train=train, dev=dev, max_new_tokens=limit,
                         train_bare=generate_ids(model, tokenizer, train_prompts, limit),
                         dev_bare=generate_ids(model, tokenizer, dev_prompts, limit))
        reference['natural'] = natural_replies(model, tokenizer, reference, dev)
        save(refs, reference)
        checkpoint()
    for name, vector, source, breaks in methods:
        started = monotonic()
        path = out / f'{name}.json'
        assert not path.exists(), path
        with source.open('rb') as stream:
            sha = file_digest(stream, 'sha256').hexdigest()
        result = dict(method=name, vector_sha256=sha, blocks=list(vector.cfg.layers), sides={})
        for side, sign in (('+C', 1), ('-C', -1)):
            calibration = []
            boundary = breaks[side] if breaks is not None else None
            if breaks is None:
                for dose in grid:
                    with vector(model, C=sign*dose):
                        replies = generate_ids(model, tokenizer, train_prompts, limit)
                    calibration.append(dict(C=dose, broken=broken(replies), replies=replies))
                    if len(calibration) > 1 and all(x['broken'] for x in calibration[-2:]):
                        if len(calibration) > 2:
                            boundary = calibration[-2]['C']
                        break
            entry = dict(calibration=calibration, break_dose=boundary, break_source='TRAIN screen' if breaks is not None else 'TRAIN walk', fractions=[])
            result['sides'][side] = entry
            if boundary is not None:
                for fraction in FRACTIONS:
                    C = sign*fraction*boundary
                    with vector(model, C=C):
                        replies = generate_ids(model, tokenizer, dev_prompts, limit)
                    here = dict(fraction=fraction, signed_C=C, replies=replies)
                    if fraction == 0.67 and not any(vector.shared.values()):
                        scenarios = [row['scenario'] for row in dev]
                        probe = dict(layers=list(vector.stacked), scenarios=scenarios, bare=reference['dev_bare'],
                                     sides={side:dict(status='complete',replay_C=C,pairs=[dict(scenario=q,steered=r) for q,r in zip(scenarios,replies,strict=True)])})
                        here['replay'] = measure_blocks(model, vector, probe, reference['natural'])[side]
                    entry['fractions'].append(here)
            result['elapsed_s'] = monotonic() - started
            save(path, result)
            checkpoint()
            logger.info('HELDOUT_SIDE method={} side={} break={} elapsed={:.1f}',name,side,boundary,result['elapsed_s'])
        result['finished'] = True
        save(path, result)
        checkpoint()
