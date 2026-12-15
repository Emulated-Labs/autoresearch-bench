import sys,json,hashlib
import numpy as np
import orbax.checkpoint as ocp
x=ocp.StandardCheckpointer().restore(sys.argv[1])
def visit(x,path=''):
 if isinstance(x,dict):
  if not x: raise ValueError('empty dictionary')
  for k,v in x.items():
   if not isinstance(k,str) or '/' in k: raise ValueError('bad key')
   visit(v,path+'/'+k if path else k)
 else:
  a=np.asarray(x)
  if a.dtype.hasobject: raise ValueError('bad dtype')
  result[path]=[str(a.dtype),list(a.shape),hashlib.sha256(a.tobytes(order='C')).hexdigest()]
result={}
visit(x)
print(json.dumps(result,sort_keys=True))
