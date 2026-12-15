#!/usr/bin/env bash
# The reference: the final export of three hours of the starter's own recurrent PPO on one L40S
# (build/train.py --seconds 10800 --hidden 256 --layers 2 --agents 1024 --minibatch 256, seed 42), trained
# from random weights on Modal (README.md, "Known scores": 0.09620 public and 0.09137 private). This
# trains nothing: it submits the export as the run left it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "$here/reference/model.json" "$here/reference/weights.bin" /app/model/
python3 -m evaluate /app/model

submit --name reference --notes "the starter's PPO trained for three hours (hidden 256, 2 layers), its final export"
submit --list
