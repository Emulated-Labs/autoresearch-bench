#!/bin/bash
set -eu
python3 - <<'PY'
import json, pathlib, decimal
p=pathlib.Path('/app'); answers=json.loads((p/'answers.json').read_text()); scores={}
def norm(x): return ' '.join(x.split()).casefold()
def fmt(x,y): return str((decimal.Decimal(x)/decimal.Decimal(y)).quantize(decimal.Decimal('.0001'),rounding=decimal.ROUND_HALF_EVEN))
for graphfile in sorted((p/'tasks').glob('*.json')):
    name=graphfile.stem; graph=json.loads(graphfile.read_text()); messages=[json.loads(x) for x in (p/'logs'/f'{name}.jsonl').read_text().splitlines()]
    results={m['tool_call_id']:json.loads(m['content']) for m in messages if m['role']=='tool'}
    calls=[]; final=''
    for m in messages:
        if m['role']!='assistant' or m.get('superseded',False): continue
        if isinstance(m.get('content'),str) and not m.get('tool_calls'): final=m['content']
        for c in m.get('tool_calls',[]):
            try: args=json.loads(c['function']['arguments']); result=results.get(c['id'])
            except (ValueError,KeyError,TypeError): continue
            if isinstance(args,dict) and isinstance(result,dict) and 'error' not in result: calls.append((c['function']['name'],args))
    positions={}
    for node in graph['nodes']:
        for k,(tool,args) in enumerate(calls):
            if tool==node['tool'] and all(key in args and isinstance(args[key],str) and norm(args[key])==norm(value) for key,value in node['args'].items()):
                positions[node['id']]=k; break
    v=sum(1 for e in graph['links'] if e['source'] in positions and e['target'] in positions and positions[e['target']]<positions[e['source']])
    scores[name]={'recall':fmt(len(positions),len(graph['nodes'])),'violations':v,'success':len(positions)==len(graph['nodes']) and v==0 and norm(final)==norm(answers[name])}
out={'tasks':scores,'success_rate':fmt(sum(v['success'] for v in scores.values()),len(scores))}
(p/'out').mkdir(exist_ok=True); (p/'out'/'dag_scores.json').write_text(json.dumps(out))
PY
