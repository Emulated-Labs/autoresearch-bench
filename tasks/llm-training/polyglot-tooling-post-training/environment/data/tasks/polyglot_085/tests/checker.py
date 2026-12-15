import json, os, stat
expected = {'members':['Cargo.toml','Cargo.toml.orig','src/lib.rs','templates/render.rs'],'input':'templates/render.rs','sha256':'318c5d0102e224101247c2557bad9c09c07462bb1bf2117a3e2c243403464b36','output':'coral:tide-73'}
try:
    p='/app/answer.json'
    st=os.lstat(p)
    if not stat.S_ISREG(st.st_mode) or st.st_size > 16384: raise ValueError('invalid file')
    def pairs(items):
        d={}
        for k,v in items:
            if k in d: raise ValueError('duplicate field')
            d[k]=v
        return d
    with open(p,encoding='utf-8') as f: obj=json.load(f, object_pairs_hook=pairs)
    ok = obj == expected
    if not ok: print('Answer differs from the expected record')
except Exception as e:
    ok=False
    print('Invalid answer:', str(e))
with open('/logs/verifier/reward.txt','w') as f: f.write('1\n' if ok else '0\n')
with open('/logs/verifier/report.json','w') as f: json.dump({'correct':ok},f)
