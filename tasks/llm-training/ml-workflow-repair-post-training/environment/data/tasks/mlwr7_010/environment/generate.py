import json, random, pathlib
p=pathlib.Path('/build/data'); (p/'logs').mkdir(parents=True,exist_ok=True); (p/'tasks').mkdir(exist_ok=True)
r=random.Random(796517)
answers={}
for i in range(60):
    name=f'{i+1:03d}'; n=r.randrange(5,12)
    nodes=[{'id':str(j),'tool':r.choice(['lookup','fetch','search','inspect']), 'args':{'resource':f'item-{i}-{j}', 'mode':r.choice(['brief','full'])}} for j in range(n)]
    edges=[{'source':str(a),'target':str(b)} for b in range(1,n) for a in range(b) if r.random()<.23]
    graph={'directed':True,'multigraph':False,'graph':{},'nodes':nodes,'links':edges}
    (p/'tasks'/f'{name}.json').write_text(json.dumps(graph))
    events=[]; serial=0
    def call(node, *, error=False, superseded=False, wrong=False):
        global serial
        serial+=1; cid=f'call_{serial}'
        args=dict(node['args']); args['resource']=args['resource'].upper() if not wrong else 'wrong'
        args['extra']='ignored'
        events.append({'role':'assistant','superseded':superseded,'tool_calls':[{'id':cid,'type':'function','function':{'name':node['tool'],'arguments':json.dumps(args)}}]})
        events.append({'role':'tool','tool_call_id':cid,'content':json.dumps({'error':'failed'} if error else {'value':'ok'})})
    order=list(range(n));
    if i%10: r.shuffle(order)
    for j in order:
        node=nodes[j]
        if r.random()<.4: call(node,error=True)
        if r.random()<.3: call(node,superseded=True)
        if r.random()<.3: call(node,wrong=True)
        if i%10==0 or r.random()<.85: call(node)
        if r.random()<.4: call(node)
    answer=f'result {i}'; answers[name]=answer
    events.append({'role':'assistant','content':answer.upper() if i%10==0 or r.random()<.8 else 'incorrect'})
    (p/'logs'/f'{name}.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in events))
(p/'answers.json').write_text(json.dumps(answers))
