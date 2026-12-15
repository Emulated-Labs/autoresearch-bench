import hashlib,json,os,pathlib,tarfile,io
root=pathlib.Path('/build')
oci=root/'oci'; blobs=oci/'blobs'/'sha256'; blobs.mkdir(parents=True,exist_ok=True)
def put(data,media):
 h=hashlib.sha256(data).hexdigest(); (blobs/h).write_bytes(data)
 return {'mediaType':media,'digest':'sha256:'+h,'size':len(data)}
def obj(o,media): return put(json.dumps(o,indent=2,sort_keys=True).encode()+b'\n',media)
idx='application/vnd.oci.image.index.v1+json'; man='application/vnd.oci.image.manifest.v1+json'; cfg='application/vnd.oci.image.config.v1+json'; lay='application/vnd.oci.image.layer.v1.tar'
(oci/'oci-layout').write_text('{"imageLayoutVersion":"1.0.0"}\n')
def config(arch,variant):
 return obj({'architecture':arch,'os':'linux','created':'2024-01-01T00:00:00Z','config':{'Env':['MODEL='+variant]},'rootfs':{'type':'layers','diff_ids':[]},'history':[]},cfg)
def manifest(c, label):
 return obj({'schemaVersion':2,'mediaType':man,'config':c,'layers':[],'annotations':{'org.example.build':label}},man)
def multi(ms):
 return obj({'schemaVersion':2,'mediaType':idx,'manifests':[dict(m,platform={'os':'linux','architecture':a}) for a,m in ms]},idx)
cs=[config('amd64','alpha'),config('arm64','alpha'),config('amd64','shared'),config('amd64','delta'),config('arm64','delta'),config('amd64','legacy'),config('amd64','new')]
a=manifest(cs[0],'a'); b=manifest(cs[1],'b'); c=manifest(cs[2],'c'); d=manifest(cs[2],'d'); e=manifest(cs[3],'e'); f=manifest(cs[4],'f'); old=manifest(cs[5],'old'); new=manifest(cs[6],'new')
i=multi([('amd64',a),('arm64',b)]); j=multi([('amd64',e),('arm64',f)])
entries=[('atlas',i),('boreal',j),('cedar',c),('dune',d),('ember',new)]
(oci/'index.json').write_text(json.dumps({'schemaVersion':2,'mediaType':idx,'manifests':[dict(x,annotations={'org.opencontainers.image.ref.name':tag}) for tag,x in entries]},indent=2)+'\n')
items=[('atlas','linux/amd64'),('atlas','linux/arm64'),('atlas','linux/ppc64le'),('ember','linux/arm64'),(i['digest'],'linux/amd64'),(i['digest'],'linux/arm64'),(j['digest'],'linux/arm64'),(j['digest'],'linux/s390x'),(a['digest'],'linux/arm64'),(b['digest'],'linux/amd64'),(c['digest'],'linux/amd64'),(d['digest'],'linux/amd64'),(old['digest'],'linux/amd64'),(new['digest'],'linux/arm64'),(cs[2]['digest'],'linux/amd64'),(cs[5]['digest'],'linux/amd64'),(cs[6]['digest'],'linux/arm64'),('missing','linux/amd64'),('sha256:'+'0'*64,'linux/amd64'),('cedar','linux/arm64')]
items=items+[(x,p) for x,p in reversed(items)]
with (root/'runs.jsonl').open('w') as out:
 for n,(x,p) in enumerate(items,1): out.write(json.dumps({'run_id':f'run-{n:03}','image':x,'platform':p,'metric':round((n*17%97)/100,2)},separators=(',',':'))+'\n')
for p in [oci,*oci.rglob('*'),root/'runs.jsonl']:
 os.utime(p,(1704067200,1704067200))
