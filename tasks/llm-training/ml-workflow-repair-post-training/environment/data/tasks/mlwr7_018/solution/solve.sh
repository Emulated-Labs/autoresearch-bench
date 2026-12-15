#!/bin/sh
set -eu
python3 - <<'PY'
import glob, json, os, struct, zipfile
result = None
for path in sorted(glob.glob('/app/dduf/*.dduf')):
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        try:
            index = json.loads(z.read('model_index.json'))
        except (KeyError, ValueError):
            continue
        if not isinstance(index, dict) or any(x.compress_type != 0 for x in infos):
            continue
        weight = next(x for x in infos if x.filename.endswith('.safetensors'))
        with open(path, 'rb') as f:
            f.seek(weight.header_offset + 26)
            name_len, extra_len = struct.unpack('<HH', f.read(4))
        result = [os.path.basename(path), weight.header_offset + 30 + name_len + extra_len]
os.makedirs('/app/out', exist_ok=True)
with open('/app/out/dduf_report.json', 'w') as f:
    json.dump(result, f)
PY
