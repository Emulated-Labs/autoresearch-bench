import json, os, re, shutil, subprocess, tempfile
source='/app/workspace'
tmp=tempfile.mkdtemp()
old=tmp+'/old'; new=tmp+'/new'
shutil.copytree(source,old); shutil.copytree(source,new)
p=old+'/Cargo.toml'; s=open(p).read().replace('resolver = "2"','resolver = "1"'); open(p,'w').write(s)
for crate,feature in [('tls','tls'),('db','db'),('sdk','json')]:
 p=new+'/'+crate+'/Cargo.toml'; s=open(p).read().replace('toolkit-core = { path = "../core" }','toolkit-core = { path = "../core", features = ["'+feature+'"] }'); open(p,'w').write(s)
names=['cli','core','db','derive','examples','integration','sdk','tls','tools']
def graph(path,name):
 out=subprocess.check_output(['cargo','tree','--offline','-p','toolkit-'+name,'-e','features','--prefix','none','--format','{p} {f}'],cwd=path,text=True,stderr=subprocess.DEVNULL)
 return sorted(set(re.sub(r' \([^\n)]*/[^\n)]*\)', '',line) for line in out.splitlines()))
def features(lines):
 result=set()
 for line in lines:
  if line.startswith('toolkit-core v'):
   for f in ['default','tls','db','json','trace']:
    if f in line.split()[-1].split(','): result.add(f)
 return result
rows=[]
for name in names:
 a=graph(old,name); b=graph(new,name)
 rows.append(dict(package='toolkit-'+name,legacy=a,migrated=b,retained=sorted(features(a)&features(b)),compatible=a==b))
open('/app/answer.json','w').write(json.dumps(rows,indent=2)+'\n')
