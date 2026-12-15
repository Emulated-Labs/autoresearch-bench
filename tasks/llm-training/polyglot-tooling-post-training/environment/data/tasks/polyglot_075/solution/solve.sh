#!/bin/sh
set -eu
cd /app/project
go generate ./sdk/schema
python3 - <<'PY'
import hashlib, json, pathlib, re, shlex
root = pathlib.Path.cwd()
modules = {}
for file in root.rglob('go.mod'):
    directory = file.parent.relative_to(root).as_posix() or '.'
    modules[directory] = re.search(r'^module\s+(\S+)', file.read_text(), re.M).group(1)
directive_file = next(p for p in root.rglob('*.go') if '//go:generate ' in p.read_text())
directory = directive_file.parent
command = re.search(r'//go:generate (.*)', directive_file.read_text()).group(1)
args = shlex.split(command)
generator = (directory / args[2]).resolve().relative_to(root).as_posix()
output = directory / args[3]
inputs = [(directory / p).resolve().relative_to(root).as_posix() for p in args[4:]]
cli = root / 'cmd/dockyardctl/cmd/dockyardctl/main.go'
imports = re.findall(r'"(example\.org/[^"\n]+)"', cli.read_text())
public = next(p for p in root.rglob('doc.go') if 'Package schema exposes the public schema' in p.read_text())
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
answer = dict(modules=modules, current_cli_import=imports[0], canonical_cli_import=modules['.'] + '/' + public.parent.relative_to(root).as_posix(), generator_module=modules[generator], generation_directory=directory.relative_to(root).as_posix(), inputs={p:digest(root / p) for p in inputs}, generated_sha256=digest(output))
(root.parent / 'answer.json').write_text(json.dumps(answer) + '\n')
PY
