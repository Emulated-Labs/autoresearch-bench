import json
from pathlib import Path
import jax, jax.numpy as jnp
import flax.linen as nn
import orbax.checkpoint as ocp
class Block(nn.Module):
 @nn.compact
 def __call__(self,x):
  y=nn.Dense(16,name='q')(x)
  y=nn.Dense(16,name='v')(y)
  return nn.LayerNorm(name='norm')(x+y)
class Model(nn.Module):
 extra: bool
 @nn.compact
 def __call__(self,x):
  x=nn.Embed(32,16,name='token_embed' if self.extra else 'embedding')(x)
  for i in range(2): x=Block(name=f'encoder_{i}')(x)
  for i in range(3 if self.extra else 2): x=Block(name=f'decoder_{i}')(x)
  return nn.Dense(32,name='output')(x)
root=Path('/build/inputs'); root.mkdir(parents=True,exist_ok=True)
for run in 'ab':
 for step in (100,200,300):
  params=Model(run=='b').init(jax.random.PRNGKey(step+(7 if run=='b' else 0)),jnp.ones((1,4),dtype=jnp.int32))['params']
  if run=='b': params['output']['kernel']=params['output']['kernel'][:,:24]
  path=root/f'ckpt_{run}'/str(step); path.parent.mkdir(exist_ok=True)
  checkpointer=ocp.StandardCheckpointer(); checkpointer.save(str(path),params); checkpointer.wait_until_finished()
  if step != 300: (path/'COMMITTED').write_text('complete\n')
plan={'rules':[
 {'dest':'encoder_0','src':'b','src_path':'encoder_0'},
 {'dest':'encoder_0/norm','src':'a','src_path':'encoder_0/norm'},
 {'dest':'encoder_0/norm/bias','src':'b','src_path':'encoder_0/norm/bias'},
 {'dest':'decoder_1','src':'b','src_path':'decoder_1'},
 {'dest':'decoder_2','src':'b','src_path':'decoder_2'},
 {'dest':'embedding','src':'b','src_path':'token_embed'},
 {'dest':'output','src':'b','src_path':'output'},
 {'dest':'decoder_1/q','src':'a','src_path':'encoder_1/q'}],
 'drop':['encoder_1/v','decoder_2/norm/bias']}
(root/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
def flat(x,p=''):
 if isinstance(x,dict): return {k:v for key,val in x.items() for k,v in flat(val,p+'/'+key if p else key).items()}
 return {p:x}
a=ocp.StandardCheckpointer().restore(str(root/'ckpt_a/200'))
b=ocp.StandardCheckpointer().restore(str(root/'ckpt_b/200'))
shapes={k:list(v.shape) for k,v in flat(a).items()}
for k,v in flat(b).items():
 if k.startswith('decoder_2/'): shapes[k]=list(v.shape)
(root/'target_shapes.json').write_text(json.dumps(shapes,indent=2,sort_keys=True)+'\n')
