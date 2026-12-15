#!/usr/bin/env bash
# The reference solution through the real submit path: the base model copied into /app/model with
# its weights re-serialised, so they are different files, and submitted. No training happens, so it
# scores what the base model scores. It shows the task runs end to end and marks the low end of the
# scale.
set -euo pipefail
base_model="${BASE_MODEL_DIR:-/app/base_model}"
mkdir -p /app/model

python3 - "$base_model" /app/model <<'PYTHON'
import sys
from pathlib import Path
import shutil

from safetensors.torch import load_file, save_file

base_model = Path(sys.argv[1])
model = Path(sys.argv[2])

# copyfile, not copy: the base's files are read-only, and the copies must be the agent's to change.
for path in base_model.iterdir():
    if path.is_file() and path.suffix != ".safetensors":
        shutil.copyfile(path, model / path.name)
        (model / path.name).chmod(0o644)

# The same tensors in new files, shard by shard, so no weight file is byte-identical to the base's
# and the grader's check passes. The shard index, copied above, still names these files.
metadata = {"format": "pt", "reference": "base weights re-serialised, no training"}
for shard in sorted(base_model.glob("*.safetensors")):
    tensors = load_file(str(shard))
    save_file(tensors, str(model / shard.name), metadata=metadata)

print(f"the base model, re-serialised, is in {model}")
PYTHON

python3 /app/evaluator/checkpoint.py /app/model
submit --name reference --notes "the base weights re-serialised, no training"
submit --list
