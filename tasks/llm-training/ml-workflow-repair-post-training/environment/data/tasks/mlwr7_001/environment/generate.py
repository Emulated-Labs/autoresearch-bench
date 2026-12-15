import os
from pathlib import Path
import pyarrow as pa
import pyarrow.parquet as pq
root = Path('/build/events')
def write(rel, n, columns=None):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {'event_id': list(range(n))}
    for key, value in (columns or {}).items():
        data[key] = pa.array([value] * n, type=pa.string())
    pq.write_table(pa.table(data), path)
write('country=Brazil/day=2024-01-01/source=web/a.parquet', 3)
write('country=Brazil/day=2024-01-01/source=web/b.parquet', 2, {'country':'Brazil'})
write('country=Brazil/day=2024-01-02/source=store/a.parquet', 4, {'source':'store'})
write('country=Japan/day=2024-01-01/source=web/a.parquet', 6, {'day':'2024-01-01'})
write('country=Japan/day=2024-01-01/source=web/b.parquet', 1)
write('country=Japan/day=2024-01-02/source=store/a.parquet', 5)
write('country=New%20Zealand/day=2024-01-01/source=web/a.parquet', 2, {'country':'New Zealand'})
write('country=New%20Zealand/day=2024-01-02/source=store/a.parquet', 3)
write('country=Brazil/day=2024-01-01/source=web/conflict.parquet', 4, {'source':'store'})
write('country=Japan/day=2024-01-02/source=store/conflict.parquet', 2, {'country':'Brazil'})
write('country=Brazil/day=2024-01-01/misplaced.parquet', 2)
p = root / 'country=Japan/day=2024-01-01/source=web/broken.parquet'
p.write_bytes(b'broken parquet')
for p in [root, *root.rglob('*')]: os.utime(p, (1700000000, 1700000000))
