#!/bin/bash
set -eu
python3 - <<'PY'
import csv,json,os,xml.etree.ElementTree as ET
configs=[x['config'] for x in json.load(open('/app/ovms/config.json'))['model_config_list']]
states={}
for cfg in configs:
    model=ET.parse(cfg['base_path']+'/1/model.xml')
    dims=tuple(map(int,model.find('.//layer[@type="Parameter"]/data').attrib['shape'].split(',')))
    rules=[]
    if cfg.get('shape','auto')!='auto':
        for part in cfg['shape'].strip('()').split(','):
            bounds=list(map(int,part.split(':')))
            rules.append((bounds[0],bounds[-1]))
    states[cfg['name']]={'cfg':cfg,'start':dims,'current':dims,'rules':rules,'counts':[0,0,0]}
for line in open('/app/requests.jsonl'):
    req=json.loads(line); state=states[req['model']]; shape=tuple(req['shape']); cfg=state['cfg']
    if state['rules']: valid=all(lo<=v<=hi for v,(lo,hi) in zip(shape,state['rules']))
    elif cfg.get('batch_size')=='auto': valid=shape[1:]==state['start'][1:]
    else: valid=True
    if not valid: state['counts'][2]+=1; continue
    state['counts'][0]+=1
    if not state['rules'] and shape!=state['current']:
        state['counts'][1]+=1; state['current']=shape
os.makedirs('/app/out',exist_ok=True)
with open('/app/out/ovms_replay.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n');w.writerow(['model','served','reloads','rejected'])
    for name,state in sorted(states.items()): w.writerow([name,*state['counts']])
PY
