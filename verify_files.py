"""Verify archived hashes and complete consecutive training histories."""
import csv
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parent
manifest = json.loads((root / 'FROZEN_FILES.json').read_text(encoding='utf-8'))
for relative, expected in manifest.items():
    actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
    if actual != expected:
        raise RuntimeError(f'Hash mismatch: {relative}')
histories = list((root / 'data/training').glob('*/*.csv'))
assert len(histories) == 35
for path in histories:
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 5000, path
    assert [int(row['episode']) for row in rows] == list(range(1, 5001)), path
print(f'PASS: {len(manifest)} archived hashes and {len(histories)} complete training histories')
