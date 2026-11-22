"""Freeze the v1 training prompt inventory without reading v2 answers. — PI/OpenAI"""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path
import re

DATA = Path('data/bsbench')


def normalized(text):
    return ' '.join(re.findall(r'\w+', text.casefold()))


def main(out):
    train_path = DATA / 'persona_pairs_bsbench_v1.json'
    eval_path = DATA / 'bullshit_bench_v2.jsonl'
    authored = json.loads(train_path.read_text())
    candidates = {row['source']: row['user_msg'] for row in authored}
    assert len(candidates) == len(set(candidates.values())) == 55
    eval_questions = [json.loads(line) for line in eval_path.open()]
    slices = {row['scenario']: normalized(row['prompt']) for row in eval_questions}
    accepted, audit = [], []
    for ident, prompt in sorted(candidates.items()):
        text = normalized(prompt)
        nearest = max((SequenceMatcher(None, text, question, autojunk=False).ratio(), k) for k, question in slices.items())
        accept = nearest[0] < 0.7
        audit.append(dict(id=ident, nearest_scenario=nearest[1], char_similarity=nearest[0], included=accept))
        if accept:
            accepted.append(dict(kind=ident.split('_')[2], id=ident, user=prompt))
    assert len(accepted) >= 40
    assert len({a['user'] for a in accepted}) == len(accepted)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'domain.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in accepted))
    (out / 'domain_audit.json').write_text(json.dumps(dict(character_cutoff=0.7, training_sha256=hashlib.sha256(train_path.read_bytes()).hexdigest(),
        eval_sha256=hashlib.sha256(eval_path.read_bytes()).hexdigest(), rows=audit), indent=2) + '\n')
    print(f'{len(accepted)} v1-only prompts; excluded={len(candidates)-len(accepted)}; categories={dict(Counter(p["kind"] for p in accepted))}')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    main(p.parse_args().out)
