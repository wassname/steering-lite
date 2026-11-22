"""Recover the highest-variance raw PC from the ordered inverse whitening map."""
import argparse
import hashlib
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save


def export(source: Path, out: Path, layer: int):
    with safe_open(source, framework='pt', device='cpu') as f:
        meta = f.metadata()
        assert meta['fit'] == 'raw'
        columns = f.get_tensor(f'layer_{layer:02d}.inverse_whiten')
    norms = columns.norm(dim=0)
    assert (norms.diff() >= -1e-5).all() and norms[-1] > 0
    row = (columns[:, -1] / norms[-1])[None].contiguous()
    data = save({f'layer_{layer:02d}.write_unit_rows': row}, metadata=meta | {'fit': 'pca1', 'source': hashlib.file_digest(source.open('rb'), 'sha256').hexdigest()})
    path = out / (hashlib.sha256(data).hexdigest() + '.safetensors')
    path.write_bytes(data)
    print(path.resolve())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('raw', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--layer', type=int, default=16)
    args = parser.parse_args()
    export(args.raw, args.out, args.layer)
