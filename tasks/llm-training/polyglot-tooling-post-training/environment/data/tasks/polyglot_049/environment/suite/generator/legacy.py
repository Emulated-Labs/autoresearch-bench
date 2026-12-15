#!/usr/bin/env python3
"""Historical defaults used by the retired generator."""
import json, sys
from pathlib import Path
from engine import render

def profile(config, schema):
    target=schema['target']; override=config.get('targets',{}).get(target,{})
    # In v1, async clients got suffixes only for the blocking adapter.
    names=override.get('names', 'alias' if target in ('catalog','identity') else 'operation')
    return {'names':names, 'async_suffix':override.get('async_suffix',target=='billing'),
            'serde':override.get('serde', target!='search'),
            'features':override.get('features', ['json'] if target in ('catalog','search') else ['json','blocking'])}
if __name__=='__main__':
    cfg=json.loads(Path(sys.argv[1]).read_text()); schema=json.loads(Path(sys.argv[2]).read_text())
    Path(sys.argv[3]).write_text(json.dumps(render(schema,profile(cfg,schema)),sort_keys=True)+'\n')
