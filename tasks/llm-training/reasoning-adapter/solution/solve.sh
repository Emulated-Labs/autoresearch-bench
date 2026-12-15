#!/usr/bin/env bash
# The baseline through the real submit path: the sample adapter, which changes nothing, so it
# scores what the base model scores.
set -euo pipefail
cd /app

rm -rf adapter
mkdir adapter
cp /app/sample_adapter/adapter_config.json /app/sample_adapter/adapter_model.safetensors adapter/
chmod u+w adapter/*

python3 /app/metric.py adapter
submit --name baseline --notes "the sample adapter, which changes nothing: the base model's own score"
submit --list
