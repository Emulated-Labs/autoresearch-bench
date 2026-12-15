import json, zipfile, struct, os, pathlib
p = pathlib.Path('/build/dduf')
p.mkdir(parents=True, exist_ok=True)
header = json.dumps({'tensor': {'dtype': 'F32', 'shape': [4], 'data_offsets': [0, 16]}}, separators=(',', ':')).encode()
header += b' ' * (-len(header) % 8)
weight = struct.pack('<Q', len(header)) + header + struct.pack('<4f', 1, 2, 3, 4)
for i in range(1, 4):
    entries = {'model_index.json': b'{}' if i != 3 else b'[]', 'model/config.json': b'{}', 'model/weights.safetensors': weight}
    with zipfile.ZipFile(p / f'archive-{i:02}.dduf', 'w') as z:
        for name, data in entries.items():
            info = zipfile.ZipInfo(name, (2020, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED if i == 2 and name == 'model/config.json' else zipfile.ZIP_STORED
            z.writestr(info, data)
for f in p.iterdir(): os.utime(f, (946684800, 946684800))
