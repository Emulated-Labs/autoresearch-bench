import io, json, os, stat, zipfile
import numpy as np

OUT='/app/out'
def regular(path, limit):
    st=os.lstat(path)
    if not stat.S_ISREG(st.st_mode) or st.st_size>limit: raise ValueError('invalid file')
    with open(path,'rb') as f: return f.read(limit+1)

def check():
    if not stat.S_ISDIR(os.lstat(OUT).st_mode): raise ValueError('output is not a directory')
    expected_names=json.load(open('/tests/expected.json'))
    names=json.loads(regular(OUT+'/layers.json',65536).decode('utf8'))
    if names!=expected_names: raise ValueError('layer list mismatch')
    expected=np.load('/tests/expected.npz',allow_pickle=False)
    raw=regular(OUT+'/int8.npz',2_000_000)
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        entries=z.infolist()
        if len(entries)!=len(expected.files) or len({e.filename for e in entries})!=len(entries): raise ValueError('archive entries')
        if {e.filename for e in entries}!={k+'.npy' for k in expected.files}: raise ValueError('archive names')
        for e in entries:
            target=expected[e.filename[:-4]]
            if e.file_size>target.nbytes+1024 or e.file_size>2_000_000: raise ValueError('entry too large')
            data=z.read(e)
            f=io.BytesIO(data)
            version=np.lib.format.read_magic(f)
            shape, fortran, dtype=np.lib.format._read_array_header(f,version, max_header_size=1024)
            if shape!=target.shape or dtype!=target.dtype or dtype.hasobject: raise ValueError('array shape or dtype')
            if len(data)-f.tell()!=target.nbytes: raise ValueError('array length')
            array=np.load(io.BytesIO(data),allow_pickle=False)
            if dtype==np.dtype('int8'):
                ok=np.array_equal(array,target)
            else:
                ok=np.isfinite(array).all() and np.all(np.abs(array.astype('f8')-target.astype('f8'))<=1e-7)
            if not ok: raise ValueError('array mismatch: '+e.filename)
    return True

try:
    check()
except Exception as e:
    print('Rejected:',str(e),flush=True)
else:
    with open('/logs/verifier/reward.txt','w') as f: f.write('1\n')
    with open('/logs/verifier/report.json','w') as f: json.dump({'result':'accepted'},f)
    print('Accepted',flush=True)
