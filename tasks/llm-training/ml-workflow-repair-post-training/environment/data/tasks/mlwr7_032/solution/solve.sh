#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import collections, glob, json, os
answers = {}
for path in sorted(glob.glob('/app/traces/run_*.json')):
    events = json.load(open(path))['traceEvents']
    steps = [e for e in events if e.get('name','').startswith('ProfilerStep#') and e.get('ph') == 'X']
    counts = []
    for step in steps:
        lo, hi = step['ts'], step['ts'] + step['dur']
        backward = min(e['ts'] for e in events if e.get('name') == 'Backward' and lo <= e.get('ts',-1) < hi)
        counts.append(sum(e.get('name') == 'aten::linear' and backward <= e.get('ts',-1) < hi for e in events))
    frequencies = collections.Counter(counts)
    count = min(frequencies, key=lambda x: (-frequencies[x], x))
    answers[os.path.basename(path).removesuffix('.json')] = next(s for s in range(1,13) if 2*(12//s)*(s-1) == count)
with open('/app/out/segments.json','w') as f: json.dump(answers, f)
PY
