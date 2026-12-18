"""Restore the included recordings exactly; run once before training."""

import gzip
from hashlib import sha256
import json
from pathlib import Path


root = Path(__file__).resolve().parent
manifest = json.loads((root / "manifest.json").read_text())
for name, record in manifest.items():
    target = root / name
    assert not target.exists(), f"Recording already exists: {name}"
    with gzip.open(target.with_name(target.name + ".gz"), "rb") as source:
        data = source.read()
    assert sha256(data).hexdigest() == record["sha256"], f"Checksum mismatch: {name}"
    target.write_bytes(data)
print(f"Restored {len(manifest)} original recordings.")
