import hashlib,json,pathlib
root=pathlib.Path(__file__).resolve().parent.parent
config=json.loads((root/'release/components.json').read_text())
entries=[]
for item in config['components']:
    path=root/'dist/stage'/item['path']
    entries.append({**item,'sha256':hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None})
out={'package':config['package'],'version':config['version'],'components':entries}
(root/'dist/manifest.json').write_text(json.dumps(out,sort_keys=True,separators=(',',':'))+'\n')
