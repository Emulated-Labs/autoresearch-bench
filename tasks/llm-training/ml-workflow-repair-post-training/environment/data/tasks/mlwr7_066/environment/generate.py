import json,random
r=random.Random(917325)
out=[]
for i in range(600):
    n=r.randrange(1,13); b=r.randrange(1,5)
    a=[[r.randrange(100,30000) for _ in range(n)] for _ in range(b)]
    m=[[r.randrange(2) for _ in range(n)] for _ in range(b)]
    k=i%15
    if k==0: a=a[0];m=m[0]
    elif k==1: a[0].append(3)
    elif k==2: m=m[:-1] if len(m)>1 else [m[0]+[0]]
    elif k==3: a=[[4]]*9;m=[[1]]*9
    elif k==4: a=[[4]*33];m=[[1]*33]
    elif k==5: a[0][0]=1.25
    elif k==6: m[0][0]=True
    elif k==7: a=[[[4,5]]];m=[[[1,1]]]
    elif k==8: a=[];m=[]
    elif k==9: a[0][0]=float(a[0][0]);m[0][0]=float(m[0][0])
    elif k==10: a=[[4]]*9;m=[[1]]*8
    elif k==11: a=[[1.5]*33];m=[[1]*33]
    elif k==12: a=[[[1.5]]];m=[[[1]]]
    out.append({'request_id':f'req-{i:04d}','input_ids':a,'attention_mask':m})
with open('/build/requests.jsonl','w') as f:
    for x in out: f.write(json.dumps(x,separators=(',',':'))+'\n')
