import pickle, types, torch

class Meta(type(torch.nn.Module)):
 def __getattr__(cls,n): return Stub()
class Stub(torch.nn.Module,metaclass=Meta):
 def __new__(cls,*a,**kw): return super().__new__(cls)
 def __init__(self,*a,**kw): pass
 def __setstate__(self,s):
  if isinstance(s,dict): self.__dict__.update(s)
  else: self.state=s
 def __getattr__(self,n):
  try: return super().__getattr__(n)
  except AttributeError: return Stub()
 def __call__(self,*a,**kw): return Stub()
classes={}
class U(pickle.Unpickler):
 def find_class(self,m,n):
  if m.startswith(('fastai','fastcore')):
   if (m,n) not in classes: classes[m,n]=type(n,(tuple if n=='fastuple' else Stub,),{})
   return classes[m,n]
  return super().find_class(m,n)
mod=types.SimpleNamespace(Unpickler=U,load=pickle.load,loads=pickle.loads,dump=pickle.dump,dumps=pickle.dumps,__name__='custom')

def load(path):
 return torch.load(path, pickle_module=mod, map_location='cpu', weights_only=False)
