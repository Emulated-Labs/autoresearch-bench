#!/usr/bin/env python3
"""SDK schema renderer. Profiles describe target-specific code generation."""
import json, re, sys
from pathlib import Path

def snake(s):
    s = re.sub(r'([A-Z]+)([A-Z][a-z])', r'\1_\2', s)
    return re.sub(r'([a-z0-9])([A-Z])', r'\1_\2', s).replace('-', '_').lower()

def render(schema, profile):
    methods=[]
    for op in schema['operations']:
        name = op['alias'] if profile['names']=='alias' and op.get('alias') else snake(op['id'])
        if profile['names']=='verb': name = op['verb'].lower()+'_'+snake(op['resource'])
        if profile['async_suffix']: name += '_async'
        methods.append(name)
    attrs=[]
    for field in schema['fields']:
        if profile['serde'] and field.get('wire') and field['wire'] != field['name']:
            attrs.append(field['name']+'='+field['wire'])
        if profile['serde'] and field.get('optional'):
            attrs.append(field['name']+'?')
    return {'methods':methods,'serde':attrs,'features':sorted(profile['features'])}

def main():
    if len(sys.argv)!=4: raise SystemExit('usage: engine.py CONFIG SCHEMA OUTPUT')
    cfg=json.loads(Path(sys.argv[1]).read_text()); schema=json.loads(Path(sys.argv[2]).read_text())
    if cfg.get('version')!=2: raise SystemExit('v2 config required')
    profile=cfg['profiles'][schema['target']]
    required={'names','async_suffix','serde','features'}
    if set(profile)!=required: raise SystemExit('profile must specify every option')
    Path(sys.argv[3]).write_text(json.dumps(render(schema,profile),sort_keys=True)+'\n')
if __name__=='__main__': main()
