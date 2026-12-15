import hashlib,json,os,stat,sys
import numpy as np
import onnx
from onnx import numpy_helper,shape_inference

def digest(b): return hashlib.sha256(b).hexdigest()
def summary(m):
 g=m.graph
 if m.functions or m.training_info or g.sparse_initializer or g.quantization_annotation: raise ValueError('unsupported graph content')
 if any(t.data_location or t.external_data for t in g.initializer): raise ValueError('external tensor data')
 names=[t.name for t in g.initializer]
 if len(set(names)) != len(names): raise ValueError('duplicate initializer')
 return {'opsets':[[x.domain,x.version] for x in m.opset_import], 'ir':m.ir_version,
  'inputs':[v.SerializeToString().hex() for v in g.input], 'outputs':[v.SerializeToString().hex() for v in g.output],
  'nodes':sorted(digest(n.SerializeToString()) for n in g.node),
  'initializers':{t.name:[t.data_type,list(t.dims),digest(numpy_helper.to_array(t).tobytes())] for t in g.initializer}}

def main():
 p='/app/out/model_static.onnx'
 if os.path.islink('/app/out'): raise ValueError('symlinked directory')
 fd=os.open(p,os.O_RDONLY|os.O_NOFOLLOW|os.O_NONBLOCK)
 with os.fdopen(fd,'rb') as f:
  st=os.fstat(f.fileno())
  if not stat.S_ISREG(st.st_mode) or st.st_size>170_000_000 or st.st_size<1: raise ValueError('invalid file')
  raw=f.read(170_000_001)
 m=onnx.load_model_from_string(raw); del raw
 got=summary(m)
 with open('/tests/expected.json') as f: want=json.load(f)
 if got != want: raise ValueError('graph or initializers differ from the required specialization')
 onnx.checker.check_model(m,full_check=True)
 copy=onnx.ModelProto();copy.CopyFrom(m);del copy.graph.value_info[:]
 inferred=shape_inference.infer_shapes(copy,data_prop=True)
 inferred_plain=shape_inference.infer_shapes(copy)
 def infos(g): return {x.name:x.SerializeToString() for x in g.value_info}
 if len(infos(m.graph))!=len(m.graph.value_info) or (infos(m.graph)!=infos(inferred.graph) and infos(m.graph)!=infos(inferred_plain.graph)): raise ValueError('value_info differs from fresh inference')
 import onnxruntime as ort
 opt=ort.SessionOptions();opt.intra_op_num_threads=2;opt.graph_optimization_level=ort.GraphOptimizationLevel.ORT_DISABLE_ALL
 session=ort.InferenceSession(m.SerializeToString(),opt,providers=['CPUExecutionProvider'])
 cases=np.load('/tests/cases.npz',allow_pickle=False)
 for i in range(10):
  out=session.run(None,{'input_ids':cases['ids'][i], 'attention_mask':cases['mask'][i]})[0]
  if out.shape!=cases['out'][i].shape or not np.allclose(out,cases['out'][i],rtol=1e-5,atol=1e-5): raise ValueError('output differs on case %d'%i)
 print('all checks passed')
 return 1

if __name__=='__main__':
 try: reward=main();reason='ok'
 except Exception as e: reward=0;reason=str(e);print('rejected:',reason,flush=True)
 with open('/logs/verifier/reward.json','w') as f: json.dump({'reward':reward},f)
 with open('/logs/verifier/report.json','w') as f: json.dump({'reason':reason},f)
