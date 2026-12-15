#!/bin/sh
set -eu
cd /app/ledgerline
sed -i 's/=0.7.4/=0.8.0/' migrate/Cargo.toml
cargo update --offline
python3 - <<'PY'
import json, tomllib
with open('Cargo.lock', 'rb') as f:
    lock = tomllib.load(f)
packages = [{'name': p['name'], 'version': p['version'], 'source': p['source'], 'integrity': p['checksum']} for p in lock['package'] if 'source' in p]
packages.sort(key=lambda p:(p['name'], p['version'], p['source']))
with open('/app/answer.json', 'w') as f:
    json.dump({'cases':[{'case':'linux-default','packages':packages}]}, f, separators=(',', ':'))
PY
