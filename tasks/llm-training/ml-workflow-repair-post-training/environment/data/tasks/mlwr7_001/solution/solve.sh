#!/bin/bash
set -eu
python3 - <<'PY'
from pathlib import Path
from urllib.parse import unquote
from collections import Counter
import json
import pyarrow.parquet as pq
root = Path('/app/events')
counts, bad = Counter(), []
keys = ('country', 'day', 'source')
for file in root.rglob('*'):
    if not file.is_file():
        continue
    rel = file.relative_to(root).as_posix()
    parts = rel.split('/')
    if len(parts) != 4 or not parts[-1].endswith('.parquet') or any(not parts[i].startswith(k + '=') for i, k in enumerate(keys)):
        bad.append(rel)
        continue
    values = tuple(unquote(parts[i].split('=', 1)[1], encoding='utf-8', errors='strict') for i in range(3))
    try:
        parquet = pq.ParquetFile(file)
        for key, value in zip(keys, values):
            if key in parquet.schema_arrow.names and any(x != value for x in parquet.read(columns=[key]).column(key).to_pylist()):
                raise ValueError('partition mismatch')
        counts[values] += parquet.metadata.num_rows
    except Exception:
        bad.append(rel)
result = {'partitions': [list(key) + [counts[key]] for key in sorted(counts)], 'quarantine': sorted(bad)}
Path('/app/out').mkdir(exist_ok=True)
Path('/app/out/result.json').write_text(json.dumps(result, ensure_ascii=False) + '\n', encoding='utf-8')
PY
