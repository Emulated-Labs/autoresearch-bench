import json, math, os, stat, struct, tempfile

def unique(pairs):
    d = {}
    for k, v in pairs:
        if k in d: raise ValueError('duplicate key')
        d[k] = v
    return d

def check():
    root = os.open('/app', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    out = os.open('out', os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW, dir_fd=root)
    fd = os.open('weights.safetensors', os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=out)
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 5000000: raise ValueError('file type or size')
    with os.fdopen(fd, 'rb') as f: blob = f.read(5000001)
    if len(blob) < 8: raise ValueError('short file')
    length = struct.unpack_from('<Q', blob)[0]
    if length > 100000 or 8 + length > len(blob): raise ValueError('header length')
    header = json.loads(blob[8:8+length], object_pairs_hook=unique, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('constant')))
    if not isinstance(header, dict): raise ValueError('header')
    metadata = header.pop('__metadata__', None)
    if metadata is not None and (not isinstance(metadata, dict) or any(not isinstance(k,str) or not isinstance(v,str) for k,v in metadata.items())): raise ValueError('metadata')
    expected = json.load(open('/tests/expected.json'))
    target = open('/tests/expected.bin','rb').read()
    if set(header) != set(expected): raise ValueError('names')
    data = memoryview(blob)[8+length:]; spans=[]
    for name, (shape, start, end) in expected.items():
        h=header[name]
        if not isinstance(h,dict) or set(h) != {'dtype','shape','data_offsets'} or h['dtype'] != 'F32' or h['shape'] != shape or any(type(x) is not int for x in h['shape']): raise ValueError('tensor metadata: '+name)
        offsets=h['data_offsets']
        if not isinstance(offsets,list) or len(offsets)!=2 or any(type(x) is not int for x in offsets): raise ValueError('offsets')
        a,b=offsets
        if a < 0 or b<a or b>len(data) or b-a != end-start: raise ValueError('span')
        spans.append((a,b))
        for (got,), (want,) in zip(struct.iter_unpack('<f',data[a:b]),struct.iter_unpack('<f',target[start:end])):
            if not math.isfinite(got) or abs(got-want)>1e-7: raise ValueError('value: '+name)
    cursor=0
    for a,b in sorted(spans):
        if a!=cursor: raise ValueError('overlapping or missing data')
        cursor=b
    if cursor!=len(data): raise ValueError('extra data')

try:
    check()
except Exception as e:
    print('Rejected:', str(e), flush=True)
else:
    with open('/logs/verifier/report.json','w') as f: json.dump({'valid':True,'reward':1,'result':'accepted'},f)
    fd, path = tempfile.mkstemp(prefix='.reward-', dir='/logs/verifier')
    with os.fdopen(fd,'w') as f: json.dump({'reward':1},f)
    os.replace(path,'/logs/verifier/reward.json')
