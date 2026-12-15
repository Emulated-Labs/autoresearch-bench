#!/bin/bash
set -euo pipefail
mkdir -p /app/out
OPENBLAS_NUM_THREADS=1 python3 - <<'PY'
import json, shutil, tempfile
from datetime import datetime
from qdrant_client import QdrantClient, models

def matches(f, payload):
    def condition(c):
        if any(k in c for k in ('must', 'should', 'must_not')):
            return matches(c, payload)
        if 'is_empty' in c:
            v = payload.get(c['is_empty']['key'])
            return v is None or v == []
        v = payload.get(c['key'])
        if v is None or v == []:
            return False
        if 'match' in c:
            m = c['match']
            def test(x):
                if 'value' in m: return x == m['value']
                if 'any' in m: return x in m['any']
                return x not in m['except']
            return any(test(x) for x in (v if isinstance(v, list) else [v]))
        r = c['range']
        def convert(x):
            return datetime.fromisoformat(x.replace('Z', '+00:00')) if isinstance(x, str) else x
        v = convert(v)
        return ('gte' not in r or v >= convert(r['gte'])) and ('lt' not in r or v < convert(r['lt']))
    return (all(condition(c) for c in f.get('must', []))
            and ('should' not in f or any(condition(c) for c in f['should']))
            and not any(condition(c) for c in f.get('must_not', [])))

with tempfile.TemporaryDirectory() as d:
    shutil.copytree('/app/qdrant_snapshot', d+'/storage')
    client = QdrantClient(path=d+'/storage')
    points, offset = client.scroll('support', limit=10000, with_payload=True)
    assert offset is None
    with open('/app/queries.jsonl') as inp, open('/app/out/results.jsonl','w') as out:
        for line in inp:
            q = json.loads(line)
            eligible = {p.id for p in points if matches(q['filter'], p.payload)}
            hits = client.query_points('support', query=q['vector'], search_params=models.SearchParams(exact=True), limit=len(points), with_payload=False).points
            hits = sorted((x for x in hits if x.id in eligible and x.score >= q['score_threshold']), key=lambda x:(-x.score, x.id))
            print(json.dumps({'qid':q['qid'], 'ids':[x.id for x in hits[:q['limit']]]}, separators=(',',':')), file=out)
    client.close()
PY
