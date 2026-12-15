import json, struct, os, sys
import numpy as np
rng=np.random.default_rng(731932)
out='/out'
os.makedirs(out,exist_ok=True)
items=[
 ('token_embd.weight','model.embed_tokens.weight',(4,4),'f'),
 ('output_norm.weight','model.norm.weight',(4,),'f'),
 ('output.weight','lm_head.weight',(4,4),'f'),
 ('blk.0.attn_q.weight','model.layers.0.self_attn.q_proj.weight',(4,4),'f'),
 ('blk.0.attn_v.weight','model.layers.0.self_attn.v_proj.weight',(4,4),'f'),
 ('blk.0.ffn_norm.weight','model.layers.0.post_attention_layernorm.weight',(4,),'f'),
]
faults={1:'stale',4:'stale'}
arrays={}; chunks=[]
for idx,(gn,hn,shape,kind) in enumerate(items):
 a=(rng.standard_normal(shape)*0.08).astype('<f4'); arrays[hn]=a
 b=a.copy()
 if faults.get(idx)=='stale': b += (rng.standard_normal(shape)*0.0018).astype('<f4')
 raw=b.tobytes(); typ=0
 chunks.append((gn,shape,typ,raw))
# safetensors format
header={}; payload=bytearray()
for name,a in arrays.items():
 start=len(payload); payload.extend(a.tobytes()); header[name]={'dtype':'F32','shape':list(a.shape),'data_offsets':[start,len(payload)]}
h=json.dumps(header,separators=(',',':')).encode(); h+=b' '*((-len(h))%8)
open(out+'/model.safetensors','wb').write(struct.pack('<Q',len(h))+h+payload)
def s(x):
 x=x.encode(); return struct.pack('<Q',len(x))+x
info=bytearray(); data=bytearray()
for name,shape,typ,raw in chunks:
 data.extend(b'\0'*((-len(data))%32)); off=len(data); data.extend(raw)
 info+=s(name)+struct.pack('<I',len(shape))+b''.join(struct.pack('<Q',n) for n in shape[::-1])+struct.pack('<IQ',typ,off)
# GGUF v3, no metadata
prefix=b'GGUF'+struct.pack('<IQQ',3,len(chunks),0)+info
prefix+=b'\0'*((-len(prefix))%32)
open(out+'/model.gguf','wb').write(prefix+data)
