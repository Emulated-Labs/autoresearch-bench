#!/usr/bin/env python3
"""Syntax converter: only explicitly specified v1 options are carried forward."""
import json,sys
from pathlib import Path
cfg=json.loads(Path(sys.argv[1]).read_text())
def convert(over):
    p={'names':'verb','async_suffix':False,'serde':False,'features':['json','blocking','tls']}
    p.update(over)
    return p
out={'version':2,'profiles':{t:convert(cfg.get('targets',{}).get(t,{})) for t in cfg['targets']}}
Path(sys.argv[2]).write_text(json.dumps(out,indent=2)+'\n')
