#!/bin/sh
set -eu
mkdir -p /app/out
python3 - <<'PY'
import csv, json
sessions = {}
with open('/app/batches.csv', newline='') as f:
    for row in csv.DictReader(f):
        session = int(row['session'])
        position = [int(row['epoch']), int(row['batch'])]
        sessions.setdefault(session, []).append(position)
backups = []
for session in sorted(sessions)[:-1]:
    positions = sessions[session]
    last_save = (len(positions) // 4) * 4 - 1
    backups.append(positions[last_save])
with open('/app/out/resume.json', 'w') as f:
    json.dump({'backups': backups}, f)
PY
