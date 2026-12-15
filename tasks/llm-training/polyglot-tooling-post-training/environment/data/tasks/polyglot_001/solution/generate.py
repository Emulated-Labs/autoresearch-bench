import hashlib,json,pathlib,re,subprocess,tempfile,shutil
root=pathlib.Path('/app/repo')
files=sorted((root/'migrations').glob('*.up.sql'),key=lambda x:int(x.name.split('_')[0]))
queries=sorted((root/'queries').glob('*.sql'))
with tempfile.TemporaryDirectory() as td:
 d=pathlib.Path(td)
 shutil.copytree(root/'migrations',d/'migrations'); shutil.copytree(root/'queries',d/'queries')
 yaml='version: "2"\nsql:\n  - engine: sqlite\n    schema:\n'+''.join(f'      - migrations/{f.name}\n' for f in files)+'    queries: queries\n    gen:\n      go:\n        package: db\n        out: internal/db\n'
 (d/'sqlc.yaml').write_text(yaml)
 subprocess.run(['sqlc','generate'],cwd=d,check=True)
 sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
 obj={'order':[str(f.relative_to(root)) for f in files], 'inputs':[{'path':str(f.relative_to(root)),'sha256':sha(f)} for f in sorted(files+queries,key=lambda f:str(f.relative_to(root)))], 'outputs':[{'path':str(f.relative_to(d)),'sha256':sha(f)} for f in sorted((d/'internal/db').glob('*.go'))]}
 print(json.dumps(obj,indent=2))
