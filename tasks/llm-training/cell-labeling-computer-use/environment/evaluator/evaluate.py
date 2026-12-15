"""Official inference and scoring. Operator traces/resume never enter model observations."""
import argparse,hashlib,json,os,tempfile,time,shutil
from pathlib import Path
import numpy as np
from cellabel import LabelApp
from policy import CONTRACT
from context import prepare_context
from inference_cache import PredictionCache
from checkpoint import validate,weight_files
from runner import rollout,atomic_json
from metric import from_app,from_labels,decode_rle,score_instances,aggregate

def fingerprint(submission,data):
    h=hashlib.sha256()
    files=list(Path(submission).iterdir())+list(Path(data).rglob('*'))
    files += list(Path(__file__).parent.glob('*.py'))+list((Path(__file__).parent/'cellabel').glob('*.py'))
    h.update(json.dumps(CONTRACT,sort_keys=True).encode())
    for p in sorted((p for p in files if p.is_file()),key=lambda p:str(p)):
        h.update(p.name.encode()+b'\0')
        with p.open('rb') as f:
            while chunk:=f.read(8*1024**2):h.update(chunk)
    return h.hexdigest()

def predictor(submission,base):
    import torch,cv2
    from safetensors.torch import load_file
    from tiny_vlm import TinyVLM,TinyProcessor
    if not torch.cuda.is_available():raise RuntimeError('official inference requires CUDA')
    torch.manual_seed(0);np.random.seed(0);cv2.setNumThreads(1);torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.use_deterministic_algorithms(True)
    policy=validate(submission,base)
    model=TinyVLM().to(dtype=torch.bfloat16)
    state={}
    for p in weight_files(submission)[0]:state.update(load_file(str(p)))
    model.load_state_dict(state,strict=True);model=model.cuda().eval()
    proc=TinyProcessor();input_cache=PredictionCache()
    prepare_context(proc,policy,np.zeros((540,512,3),dtype=np.uint8),{'turns':[],'memory':''})
    def predict(screens,histories):
        if len(screens)!=1 or len(histories)!=1:raise ValueError('fixed single-episode inference')
        prepared=[prepare_context(proc,policy,screens[0],histories[0])]
        key=input_cache.key(prepared);previous=input_cache.get(key)
        if previous is not None:return previous
        text,images,count=prepared[0]
        if count+policy['max_new_tokens']>policy['context_tokens']:raise ValueError('context exceeded')
        tokens=proc(text=[text],images=[images])['input_ids']
        ids=torch.tensor(tokens,device='cuda',dtype=torch.long)
        with torch.inference_mode():
            memory=model.encode_images(proc.pixels(images,'cuda',torch.bfloat16))
            result=[model.generate(ids,memory,policy['max_new_tokens'])]
        input_cache.put(key,result)
        return result
    predict.policy=policy
    return predict

def evaluate(submission,data,base,output,resume=False,episode_ids=None):
    import tifffile,torch
    start=time.monotonic();data=Path(data);out=Path(output);out.mkdir(parents=True,exist_ok=True)
    episodes=json.loads((data/'manifest.json').read_text())['episodes']
    if episode_ids is not None:
        wanted=set(episode_ids);episodes=[e for e in episodes if e['id'] in wanted]
        if {e['id'] for e in episodes}!=wanted:raise ValueError('unknown episode selector')
    if not episodes:raise ValueError('no episodes')
    identity=fingerprint(submission,data);predict=predictor(submission,base);results=[]
    for start_idx in range(0,len(episodes),CONTRACT['batch_size']):
        group=episodes[start_idx:start_idx+CONTRACT['batch_size']]
        group_id=hashlib.sha256((identity+json.dumps([e['id'] for e in group])).encode()).hexdigest()
        apps=[LabelApp.from_file(str(data/e['image']),screen=CONTRACT['screen'],status_h=CONTRACT['status_height']) for e in group]
        stats=rollout(apps,predict,group_id,out/f'batch_{start_idx:03}',resume=resume)
        for a,e,s in zip(apps,group,stats):
            if 'instances' in e:
                truth=[decode_rle(x,a.W,a.H) for x in json.loads((data/e['instances']).read_text())]
            else:truth=from_labels(tifffile.imread(data/e['mask']))
            score=score_instances(from_app(a),truth)
            r={'id':e['id'],'stratum':e['stratum'],**s,**score};results.append(r)
            atomic_json(out/(e['id']+'.state.json'),a.state())
            a.save_screenshot(str(out/(e['id']+'.png')))
            atomic_json(out/'partial_report.json',{'identity':identity,'episodes':results,'complete':False})
    result={**aggregate(results),'episodes':results,'done_rate':float(np.mean([r['done'] for r in results])),
            'invalid_rate':sum(r['invalid'] for r in results)/max(1,sum(r['steps'] for r in results)),
            'seconds':round(time.monotonic()-start,3),'gpu':torch.cuda.get_device_name(0),
            'contract_version':CONTRACT['version'],'identity':identity,'complete':True}
    atomic_json(out/'report.json',result)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',default='/app/checkpoint');p.add_argument('--data',default='/app/data')
    p.add_argument('--base',default='/app/initial_model');p.add_argument('--out',default=os.path.expanduser('~/evaluation'))
    p.add_argument('--resume',action='store_true');p.add_argument('--episode',action='append')
    a=p.parse_args();r=evaluate(a.checkpoint,a.data,a.base,a.out,a.resume,a.episode)
    print(json.dumps(r,indent=2))
