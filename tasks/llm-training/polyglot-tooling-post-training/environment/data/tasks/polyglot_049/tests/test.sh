#!/bin/sh
set -eu
python3 - <<'PY'
from pathlib import Path
import shutil
p=Path('/logs/verifier'); p.mkdir(parents=True,exist_ok=True)
for name in ('reward.json','reward.txt','report.json'):
 q=p/name
 if q.is_symlink() or q.is_file(): q.unlink()
 elif q.is_dir(): shutil.rmtree(q)
(p/'reward.txt').write_text('0\n')
(p/'report.json').write_text('{"status":"rejected"}\n')
PY
python3 /tests/checker.py
