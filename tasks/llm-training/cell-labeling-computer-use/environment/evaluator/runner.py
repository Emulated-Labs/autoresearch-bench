"""Deterministic long-horizon app controller. No model or ground-truth access here."""
import hashlib,json,math,os
from pathlib import Path
from policy import CONTRACT,apply_command,parse_response

def action_budget(width,height):
    c=CONTRACT['action_budget']
    raw=c['base']+c['per_block']*math.ceil(width*height/c['block_pixels'])
    multiple=c['round_up_to']
    return multiple*math.ceil(raw/multiple)

def atomic_json(path,value):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(json.dumps(value,separators=(',',':')))
    os.replace(tmp,p)

def restore_app(app,state):
    import numpy as np
    if (state['width'],state['height'])!=(app.W,app.H):raise ValueError('resume dimensions differ')
    app.zoom=state['zoom'];app.cx=state['cx'];app.cy=state['cy']
    app.cell_id=state['cell_id'];app.done=state['done'];app.message=state['message']
    app.cells={int(k):[np.asarray(p,dtype=float) for p in regions] for k,regions in state['cells'].items()}
    app.draft=[tuple(p) for p in state['draft']]
    if hasattr(app,'visited'):app.visited=np.asarray(state['visited'],dtype=np.uint8)

def snapshot_app(app):
    d={'width':app.W,'height':app.H,'zoom':app.zoom,'cx':app.cx,'cy':app.cy,'cell_id':app.cell_id,
       'done':app.done,'message':app.message,'cells':{str(k):[p.tolist() for p in v] for k,v in app.cells.items()},
       'draft':app.draft}
    if hasattr(app,'visited'):d['visited']=app.visited.tolist()
    return d

def rollout(apps,predict,identity,outdir,resume=False,interrupt_after=None):
    """Fixed episode slots stay in every inference batch, including finished episodes.

    Resume is operator-owned, identity-bound, and reproduces batch membership/history.
    No wall-clock cutoff contributes to the metric. Exhausting actions yields partial credit.
    """
    out=Path(outdir);out.mkdir(parents=True,exist_ok=True)
    statefile=out/'resume.json';trace=out/'actions.jsonl'
    budgets=[action_budget(a.W,a.H) for a in apps]
    histories=[{'turns':[], 'memory':''} for _ in apps];counts=[0]*len(apps);invalid=[0]*len(apps);step=0
    if resume and statefile.exists():
        state=json.loads(statefile.read_text())
        if state['identity']!=identity or state['budgets']!=budgets:raise ValueError('resume identity mismatch')
        for a,s in zip(apps,state['apps'],strict=True):restore_app(a,s)
        histories,counts,invalid,step=state['histories'],state['counts'],state['invalid'],state['step']
        if trace.exists():
            with trace.open('r+b') as f:f.truncate(state['trace_bytes'])
    elif statefile.exists() or trace.exists():
        raise ValueError('recording output already exists; use a fresh output or explicit --resume')
    with trace.open('ab') as log:
        def save():
            log.flush();os.fsync(log.fileno())
            atomic_json(statefile,{'identity':identity,'budgets':budgets,'apps':[snapshot_app(a) for a in apps],
                'histories':histories,'counts':counts,'invalid':invalid,'step':step,'trace_bytes':log.tell()})
        while any(not a.done and counts[i]<budgets[i] for i,a in enumerate(apps)):
            # Frozen finished slots preserve the exact numerical inference schedule after resume.
            screens=[a.screenshot() for a in apps]
            commands=predict(screens,histories)
            if len(commands)!=len(apps):raise ValueError('wrong inference batch length')
            for i,(a,raw) in enumerate(zip(apps,commands)):
                if a.done or counts[i]>=budgets[i]:continue
                view=a.view()
                action,memory=parse_response(getattr(predict,'policy',{}),raw)
                cmd,bad=apply_command(a,action)
                turn={'action':cmd}
                if getattr(predict,'policy',{}).get('history_images',False):
                    from context import encode_screen
                    turn['image']=encode_screen(screens[i])
                histories[i]['turns'].append(turn)
                if memory is not None:histories[i]['memory']=memory
                counts[i]+=1;invalid[i]+=int(bad)
                log.write((json.dumps({'episode':i,'step':step,'action':cmd,'invalid':bad,'view':view})+'\n').encode())
            step+=1
            if step%CONTRACT['save_every_steps']==0:save()
            if step%100==0:print(f'controller step {step}',flush=True)
            if interrupt_after is not None and step>=interrupt_after:
                save();raise InterruptedError('operator test interruption')
        save()
    return [{'steps':counts[i],'invalid':invalid[i],'budget':budgets[i],'done':a.done,
             'termination':'done' if a.done else 'action_limit'} for i,a in enumerate(apps)]
