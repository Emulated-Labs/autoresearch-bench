import json, math, os, stat, struct
from pathlib import Path

def pairs(items):
    out = {}
    for k, v in items:
        if k in out:
            raise ValueError('duplicate header key')
        out[k] = v
    return out

def read(path, untrusted=False):
    if untrusted:
        for p in ('/app', '/app/out'):
            if not stat.S_ISDIR(os.lstat(p).st_mode):
                raise ValueError('invalid parent')
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 2000000 or st.st_size < 8:
            raise ValueError('invalid file')
        with os.fdopen(fd, 'rb', closefd=False) as f:
            data = f.read(2000001)
    finally:
        os.close(fd)
    if len(data) != st.st_size:
        raise ValueError('invalid length')
    n = struct.unpack_from('<Q', data)[0]
    if n > 100000 or n + 8 > len(data):
        raise ValueError('invalid header')
    h = json.loads(data[8:8+n].decode('utf-8'), object_pairs_hook=pairs,
                   parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
    if not isinstance(h, dict):
        raise ValueError('invalid header')
    meta = h.pop('__metadata__', None)
    if meta is not None and (not isinstance(meta, dict) or any(not isinstance(x,str) or not isinstance(y,str) for x,y in meta.items())):
        raise ValueError('invalid metadata')
    names = {f'layer.{i}.{k}' for i in range(30) for k in ('key','value')}
    if set(h) != names:
        raise ValueError('wrong tensor names')
    intervals=[]
    payload=data[8+n:]
    result={}
    for name, item in h.items():
        if not isinstance(item, dict) or set(item) != {'dtype','shape','data_offsets'} or item['dtype'] != 'F32' or item['shape'] != [3,12,64] or any(type(x) is not int for x in item['shape']):
            raise ValueError('wrong tensor description')
        v=item['data_offsets']
        if not isinstance(v,list) or len(v)!=2 or any(type(x) is not int for x in v):
            raise ValueError('invalid offsets')
        a,b=v
        if a < 0 or b-a != 3*12*64*4 or b > len(payload):
            raise ValueError('invalid extent')
        intervals.append((a,b))
        result[name]=payload[a:b]
    pos=0
    for a,b in sorted(intervals):
        if a != pos: raise ValueError('overlapping or missing data')
        pos=b
    if pos != len(payload): raise ValueError('trailing data')
    return result

try:
    want=read('/tests/expected.safetensors')
    got=read('/app/out/prefix.safetensors', True)
    for name in want:
        for (x,), (y,) in zip(struct.iter_unpack('<f',got[name]),struct.iter_unpack('<f',want[name])):
            if not math.isfinite(x) or abs(x-y)>1e-5:
                raise ValueError('tensor differs: '+name)
    Path('/logs/verifier/reward.txt').write_text('1\n')
    Path('/logs/verifier/reward.json').write_text('{"reward":1}\n')
    Path('/logs/verifier/report.json').write_text('{"status":"passed"}\n')
except Exception as exc:
    print('Rejected:', type(exc).__name__, str(exc), flush=True)
