#!/usr/bin/env bash
# The reference: the final checkpoint of a 12-hour run of Claude Opus 5.5 on this task, a trained
# model with a policy that keeps no history (README.md, "Reference numbers": 0.68416 public and
# 0.62037 private, about 20 minutes of evaluation). This trains nothing; it submits the checkpoint
# as the run left it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

mkdir -p /app/checkpoint
cp "$here/checkpoint/model.safetensors" "$here/checkpoint/policy.json" /app/checkpoint/
python3 -m checkpoint /app/checkpoint

submit --name reference --notes "Claude Opus 5.5's trained checkpoint, a policy that keeps no history"
submit --list
