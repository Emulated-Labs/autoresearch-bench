#!/usr/bin/env bash
set -euo pipefail
/opt/venv-jax/bin/python "$(dirname "$0")/train_baseline.py"
python3 /app/metric.py /app/results/kappa.npy
if command -v submit > /dev/null 2>&1; then
    submit --name "unet2d-online-384k" --notes "Online 2D residual U-Net (width 40) trained on 384k simulated strong lenses."
fi
