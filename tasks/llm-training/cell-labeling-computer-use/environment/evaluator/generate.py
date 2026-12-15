"""Sample labeled development worlds from the public geometry/density distribution."""
import argparse,json,subprocess,sys,tempfile,shutil
from pathlib import Path
import numpy as np
from policy import CONTRACT

def sample(rng,i):
    geometry=['square','wide','tall'][i%3];density=['sparse','dense'][(i//3)%2]
    style=CONTRACT['styles'][(i//6)%2]
    long=int(rng.choice(CONTRACT['long_sides']))
    short=long if geometry=='square' else int(rng.choice([v for v in CONTRACT['short_sides'] if v<long]))
    w,h=(long,short) if geometry!='tall' else (short,long)
    rate=float(rng.uniform(*CONTRACT['cells_per_megapixel'][density]))
    cells=max(1,int(rng.poisson(rate*w*h/1e6)))
    params={k:float(rng.uniform(*CONTRACT[k])) for k in ('noise_scale','length_scale','width_scale')}
    params.update({k:float(rng.uniform(*v)) for k,v in CONTRACT[style].items()})
    # The image's own seed is 128 bits of the set's stream, too many for an image to be found by trying seeds.
    return {'width':w,'height':h,'stratum':geometry+'_'+density,'style':style,'requested_cells':cells,
            'seed':int.from_bytes(rng.bytes(16),'big'),'params':params}

def generate(out,n,seed,synth):
    out=Path(out)
    if (out/'manifest.json').exists():raise ValueError('dataset already exists')
    (out/'images').mkdir(parents=True,exist_ok=True);(out/'masks').mkdir(exist_ok=True)
    rng=np.random.default_rng(seed);rows=[]
    for i in range(n):
        e=sample(rng,i);ident=f'episode_{i:03d}'
        with tempfile.TemporaryDirectory() as temp:
            cmd=[sys.executable,str(Path(synth)/('generate.py' if e['style']=='dense' else 'generate_overlap.py')),
                 '--out',temp,'--seed',str(e['seed']),'--shape',str(e['height']),str(e['width']),
                 '--n-cells',str(e['requested_cells']),'--downscale','2','--composite','--smooth-px','1.5']
            for k,v in e['params'].items():cmd+=['--'+k.replace('_','-'),str(v)]
            subprocess.run(cmd,check=True,stdout=subprocess.DEVNULL)
            for key,folder in [('image','images'),('mask','masks')]:shutil.copyfile(Path(temp)/(key+'.tif'),out/folder/(ident+'.tif'))
        rows.append({'id':ident,'image':f'images/{ident}.tif','mask':f'masks/{ident}.tif',**e})
        print(ident,e['stratum'],flush=True)
    (out/'manifest.json').write_text(json.dumps({'contract_version':CONTRACT['version'],'episodes':rows},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',required=True)
    p.add_argument('--n',type=int,default=12);p.add_argument('--seed',type=int,default=12345)
    p.add_argument('--simulator',default='/app/simulator');a=p.parse_args()
    if a.n<1:p.error('n must be positive')
    generate(a.out,a.n,a.seed,a.simulator)
