#!/usr/bin/env python3
import pathlib, subprocess, sys, tomllib
root = pathlib.Path(__file__).resolve().parent
profile, destination = sys.argv[1:]
dest = pathlib.Path(destination).resolve()
dest.mkdir(parents=True, exist_ok=True)
spec = tomllib.loads((root / 'abi.toml').read_text())
prefix = spec['profiles'][profile]['prefix']
header = '#ifndef VAULT_RIDGE_H\n#define VAULT_RIDGE_H\n#include <stdint.h>\n'
for name, decl in spec['api'].items():
    header += f"{decl['result']} {prefix}{name}({decl['args']});\n"
header += '#endif\n'
(dest / 'vault_ridge.h').write_text(header)
src = (root / 'lib.rs.in').read_text().replace('@PREFIX@', prefix)
(dest / 'lib.rs').write_text(src)
subprocess.run(['rustc', '--crate-name', 'vault_ridge', '--crate-type', 'cdylib', '-C', 'opt-level=2', str(dest/'lib.rs'), '-o', str(dest/'libvault_ridge.so')], check=True)
