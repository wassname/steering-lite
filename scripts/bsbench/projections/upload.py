"""Send the two validated write bases to the bench volume, without whitening or trajectories."""
import argparse
import hashlib
import json
from pathlib import Path

import modal
from safetensors import safe_open
from safetensors.torch import save_file


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    receipt = json.loads((args.run / "alignment.json").read_text())
    cache = modal.Volume.from_name("steering-lite-bsbench-v3")
    dest = args.run / "write_bases"
    dest.mkdir(exist_ok=True)
    uploaded = {}
    for fit, source in sorted(receipt["bases"].items()):
        source_path = Path(source["path"])
        assert digest(source_path) == source["sha256"], source_path
        with safe_open(source_path, framework="pt") as f:
            writes = {name: f.get_tensor(name) for name in f.keys() if name.endswith(".write_unit_rows")}
            assert sorted(writes) == [f"layer_{layer:02d}.write_unit_rows" for layer in range(6, 25)], fit
            path = dest / (fit + ".safetensors")
            save_file(writes, path, metadata={"source_sha256": source["sha256"], **source["metadata"]})
        digest_path = path.with_name(digest(path) + path.suffix)
        path.replace(digest_path)
        remote = f"projection_bases/{digest_path.name}"
        try:
            existing = b"".join(cache.read_file(remote))
        except FileNotFoundError:
            with cache.batch_upload() as upload:
                upload.put_file(digest_path, remote)
            existing = b"".join(cache.read_file(remote))
        assert hashlib.sha256(existing).hexdigest() == digest_path.stem, remote
        uploaded[fit] = str(digest_path.resolve())
        print(fit, remote, flush=True)
    (args.run / "uploaded.json").write_text(json.dumps(uploaded, indent=2) + "\n")


if __name__ == "__main__":
    main()
