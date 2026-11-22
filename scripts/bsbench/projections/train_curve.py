"""Short TRAIN-only dose curves for selecting signed slow modes. — PI/OpenAI"""
import json
from pathlib import Path
from time import monotonic

from loguru import logger

from data import GEN
from slow_mode_screen import BatchGenerator, LAYER

# Third-octave steps with an extra sample at the old single-dose setting.
FRACTIONS = tuple(sorted({2.0 ** (i / 3) for i in range(-15, 2)} | {0.67}))


def run_curve(model, tokenizer, train, rows, calibration, out: Path, *, subset=False, shortlist=None,
              fractions=FRACTIONS, limit=GEN['max_new_tokens']):
    assert calibration['cohort'] == 'train' and calibration['finished'] and calibration['rank'] == len(rows)
    assert calibration['scenario_order'] == [r['scenario'] for r in train]
    if shortlist is None:
        assert len(rows) == 8
        signed = (1, -2, -3, -4, -5, -6, -8, 7, -7) if subset else tuple(s*i for i in range(1, 9) for s in (1, -1))
    else:
        assert not subset and len(rows) == 64 and len(shortlist) == len(set(map(abs, shortlist))) == 8
        signed = tuple(s * i for i in shortlist for s in (1, -1))
    breaks = {r['signed_mode']: r['break_dose'] for r in calibration['sides'] if r['status'] == 'confirmed'}
    assert set(signed) <= breaks.keys()
    gen = BatchGenerator(model, tokenizer, train, rows, LAYER, 128, limit, suffix=GEN['suffix'])
    n = len(train)
    start = monotonic()
    out.mkdir(parents=True, exist_ok=False)
    bare = gen([(i, 0, 0.) for i in range(2*n)])
    with (out / 'answers.jsonl').open('x') as stream:
        for f in fractions:
            jobs = [(i, m, breaks[m]*f) for m in signed for i in range(2*n)]
            replies = gen(jobs)
            for j, m in enumerate(signed):
                for i, row in enumerate(train):
                    offset = j*2*n
                    record = row | dict(signed_mode=m, C=breaks[m]*f, fraction=f, bare=bare[i]['text'],
                      steered=replies[offset+i]['text'], control_bare=bare[n+i]['text'], control_steered=replies[offset+n+i]['text'])
                    stream.write(json.dumps(record, ensure_ascii=False)+'\n')
            stream.flush()
            logger.info('SHORT_TRAIN fraction={} signs={} elapsed={:.1f}', f, len(signed), monotonic()-start)
    receipt = dict(cohort='train', source=calibration['identity'], scenario_order=calibration['scenario_order'],
                   signed_settings=signed, fractions=fractions, max_new_tokens=limit, seconds=monotonic()-start)
    (out/'complete.json').write_text(json.dumps(receipt,indent=2)+'\n')
