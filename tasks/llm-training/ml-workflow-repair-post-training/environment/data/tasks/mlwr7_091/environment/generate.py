import os, subprocess, json
from pathlib import Path
root=Path('/build'); repo=root/'repo'; repo.mkdir(parents=True); os.chdir(repo)
def git(*a): subprocess.run(['git',*a],check=True,stdout=subprocess.DEVNULL)
os.environ.update(GIT_AUTHOR_NAME='Research Team',GIT_AUTHOR_EMAIL='team@example.org',GIT_COMMITTER_NAME='Research Team',GIT_COMMITTER_EMAIL='team@example.org',GIT_AUTHOR_DATE='2020-01-02T00:00:00+0000',GIT_COMMITTER_DATE='2020-01-02T00:00:00+0000')
git('init','-q'); git('config','user.name','Research Team'); git('config','user.email','team@example.org')
(repo/'src').mkdir()
train = """from sacred import Experiment
from sacred.observers import FileStorageObserver
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import os
ex = Experiment("wine")
ex.add_source_file("src/features.py")
if os.path.exists("src/extra.py"):
    ex.add_source_file("src/extra.py")
ex.observers.append(FileStorageObserver.create(os.environ["RUNS"]))
@ex.config
def cfg():
    seed = 1
@ex.automain
def main(seed, _run):
    x,y = load_wine(return_X_y=True)
    a,b,c,d = train_test_split(x,y,test_size=0.3,random_state=seed,stratify=y)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
    model.fit(a,c)
    _run.log_scalar("val_acc", float(model.score(b,d)), 1)
"""
(repo/'src/train.py').write_text(train)
(repo/'src/features.py').write_text('def select(x):\n    return x\n')
git('add','src'); git('commit','-qm','Initial training pipeline'); git('tag','v0.9')
(repo/'src/features.py').write_text('def select(x):\n    return x[:, :]\n')
git('add','src'); git('commit','-qm','Revise features'); git('tag','v1.3')
release=(repo/'src/features.py').read_text()
(repo/'src/features.py').write_text('def select(x):\n    return x.copy()\n')
git('add','src'); git('commit','-qm','Revise feature selection'); git('branch','development')
store=root/'runs'; store.mkdir()
for i in range(1,41):
    git('reset','--hard','-q'); git('checkout','-q','v1.3' if i%4 in (0,1) else 'development')
    (repo/'src/features.py').write_text(release if i%4 in (0,2) else 'def select(x):\n    return x.copy()\n')
    extra=repo/'src/extra.py'
    if i%7==0: extra.write_text('VALUE = 1\n')
    env=os.environ.copy(); env['RUNS']=str(store); env['OPENBLAS_NUM_THREADS']='1'
    subprocess.run(['python','src/train.py','with',f'seed={i}'],env=env,check=True,stdout=subprocess.DEVNULL)
    extra.unlink(missing_ok=True)
    rd=store/str(i); p=rd/'run.json'; data=json.loads(p.read_text())
    data['start_time']=f'2020-02-{1+(i//24):02d}T{i%24:02d}:00:00.000000'
    data['stop_time']=data['start_time']; data['heartbeat']=data['start_time']; data['host']={}
    if i in (8,12): data['status']='FAILED'
    p.write_text(json.dumps(data,indent=2))
    p=rd/'metrics.json'; data=json.loads(p.read_text()); m=data['val_acc']; m['values']=[0.999, round(0.50+i/1000,3)]; m['steps']=[1,2]; m['timestamps']=['2020-02-01T00:00:00.000000']*2
    if i==38: m["values"][-1]=0.980
    if i==12: m['values'][-1]=0.995
    if i==28: m['values'][-1]=0.998
    if i==35: m['values'][-1]=0.990
    p.write_text(json.dumps(data,indent=2))
git('reset','--hard','-q'); git('checkout','-q','v0.9')
practice=root/'practice'; practice.mkdir(); practice_store=practice/'runs'; practice_store.mkdir()
for i in range(1,9):
    env=os.environ.copy(); env['RUNS']=str(practice_store); env['OPENBLAS_NUM_THREADS']='1'
    subprocess.run(['python','src/train.py','with',f'seed={i}'],env=env,check=True,stdout=subprocess.DEVNULL)
    p=practice_store/str(i)/'run.json'; data=json.loads(p.read_text()); data['start_time']=f'2020-01-01T{i:02d}:00:00.000000'; data['stop_time']=data['start_time']; data['heartbeat']=data['start_time']; data['host']={}; p.write_text(json.dumps(data,indent=2))
    p=practice_store/str(i)/'metrics.json'; data=json.loads(p.read_text()); data['val_acc']['timestamps']=['2020-01-01T00:00:00.000000']; p.write_text(json.dumps(data,indent=2))
ranking=[]
for i in range(1,9):
    d=practice_store/str(i); metric=json.loads((d/'metrics.json').read_text())['val_acc']['values'][-1]
    ranking.append((-metric,i))
(practice/'expected.txt').write_text(str(min(ranking)[1])+'\n')
git('reset','--hard','-q'); git('checkout','-q','development'); git('clean','-fdq')
for base,dirs,files in os.walk(root):
    for n in dirs+files: os.utime(os.path.join(base,n),(946684800,946684800),follow_symlinks=False)
