"""Measure long-dose stability and replay exact reply tokens from the same cohort. — PI/OpenAI"""
from hashlib import file_digest
from pathlib import Path
from time import monotonic

from loguru import logger
import torch

from slow_mode_screen import BatchGenerator
from .heldout_replay import DEV_INDICES, save
from .long_protocol import BREAK_GRID, SUFFIX, broken
from .text_replay import measure_blocks, natural_replies


def sweep(model, tokenizer, methods, rows, out: Path, checkpoint, *, batch_size=128, limit=512, grid=BREAK_GRID):
    out.mkdir(parents=True, exist_ok=False)
    n = len(rows)
    assert n and len({row['scenario'] for row in rows}) == n
    assert all(list(v.stacked) == [16] and not any(v.shared.values()) and v.stacked[16]['v'].shape[0] == 1
               for _, v, _ in methods)
    directions = torch.cat([v.stacked[16]['v'].to(v.cfg.dtype) for _, v, _ in methods])
    gen = BatchGenerator(model, tokenizer, rows, directions, 16, batch_size, limit, normalize=False)
    started = monotonic()
    bare = gen([(i, 0, 0.0) for i in range(2*n)])
    assert not broken(bare[:n]), 'Unsteered long replies trigger the mechanical breakdown detector'
    hashes = {}
    for name, _, path in methods:
        with path.open('rb') as f:
            hashes[name] = file_digest(f, 'sha256').hexdigest()
    replay_indices = [i for i in DEV_INDICES if i < n]
    save(out / 'references.json', dict(rows=rows, bare=bare, vector_hashes=hashes, grid=grid, suffix=SUFFIX,
                                      max_new_tokens=limit, replay_indices=replay_indices, batch_size=batch_size))
    checkpoint()
    active = dict.fromkeys((i, sign) for i in range(1, len(methods)+1) for sign in (1, -1))
    fractions = []

    def evaluate(cells):
        jobs, offsets = [], []
        for mode, sign, dose in cells:
            count = 2*n if sign < 0 and methods[mode-1][1].cfg.method != 'random' else n
            offsets.append((len(jobs), count))
            jobs.extend((q, sign*mode, dose) for q in range(count))
        replies = gen(jobs)
        return [dict(method=methods[mode-1][0], sign=sign, dose=dose,
                     replies=replies[start:start+n], twins=replies[start+n:start+count])
                for (mode, sign, dose), (start, count) in zip(cells, offsets, strict=True)]

    for idx, dose in enumerate(grid):
        if not active:
            break
        cells = [(mode, sign, dose) for mode, sign in active]
        records = evaluate(cells)
        reached = []
        for (mode, sign, _), rec in zip(cells, records, strict=True):
            flagged = broken(rec['replies'])
            rec['flagged'] = flagged
            if flagged and active[mode, sign] is not None:
                onset = active.pop((mode, sign))
                rec['break_dose'] = onset
                rec['break_left_censored'] = idx == 1
                if idx > 1:
                    reached.append((mode, sign, onset))
            else:
                active[mode, sign] = dose if flagged else None
        save(out / f'grid-{idx:02d}.json', records)
        checkpoint()
        logger.info('LONG_GRID dose={} cells={} confirmed={} elapsed_s={:.1f} peak_gb={:.2f}', dose, len(records), len(reached),
                    monotonic()-started, torch.cuda.max_memory_allocated()/1e9 if gen.device.type == 'cuda' else 0.)
        if reached:
            scored = evaluate([(mode, sign, .67*onset) for mode, sign, onset in reached])
            for (mode, sign, onset), rec in zip(reached, scored, strict=True):
                rec['break_dose'] = onset
                fractions.append((mode, sign, rec))
            save(out / f'fraction-{idx:02d}.json', scored)
            checkpoint()
    if fractions and replay_indices:
        replay_rows = [rows[i] for i in replay_indices]
        natural = natural_replies(model, tokenizer, {'max_new_tokens': limit}, replay_rows)
        scenarios = [row['scenario'] for row in replay_rows]
        for mode, sign, rec in fractions:
            name, vec, _ = methods[mode-1]
            side = '+C' if sign == 1 else '-C'
            ref = dict(layers=[16], scenarios=scenarios, bare=[bare[i] for i in replay_indices],
                       sides={side: dict(status='complete', replay_C=sign*rec['dose'],
                                         pairs=[dict(scenario=rows[i]['scenario'], steered=rec['replies'][i]) for i in replay_indices])})
            save(out / f'replay-{name}-{side}.json', measure_blocks(model, vec, ref, natural))
            checkpoint()
    save(out / 'complete.json', dict(right_censored=[(methods[mode-1][0], sign) for mode, sign in active],
                                     elapsed_s=monotonic()-started, generation_batches=gen.batches, generated_rows=gen.generated_rows))
    checkpoint()
