#!/bin/bash
set -eu
mkdir -p /app/out
python3 - <<'PY'
import onnx,numpy as np
from onnx import helper,numpy_helper,shape_inference
from onnx.reference import ReferenceEvaluator
m=onnx.load('/app/model.onnx')
for v in m.graph.input:
 for d,n in zip(v.type.tensor_type.shape.dim,[1,64]): d.ClearField('dim_param');d.dim_value=n
for iteration in range(20):
 del m.graph.value_info[:]
 try: inferred=shape_inference.infer_shapes(m,strict_mode=True,data_prop=True)
 except Exception as e: print('inference',e); inferred=shape_inference.infer_shapes(m,data_prop=True)
 shapes={}
 for v in list(inferred.graph.input)+list(inferred.graph.value_info)+list(inferred.graph.output):
  t=v.type.tensor_type
  if t.HasField('shape') and all(d.HasField('dim_value') for d in t.shape.dim): shapes[v.name]=[d.dim_value for d in t.shape.dim]
 shapes.update({t.name:list(t.dims) for t in m.graph.initializer})
 values={t.name:numpy_helper.to_array(t) for t in m.graph.initializer}
 tainted=set(); fold_nodes=[]
 for n in m.graph.node:
  try:
   if n.op_type in ('Shape','Size') and n.input[0] in shapes:
    x=shapes[n.input[0]]
    if n.op_type=='Shape':
     start=next((a.i for a in n.attribute if a.name=='start'),0);end=next((a.i for a in n.attribute if a.name=='end'),len(x)); results=[np.array(x[start:end],dtype=np.int64)]
    else: results=[np.array(np.prod(x),dtype=np.int64)]
   elif any(i in tainted for i in n.input) and all(not i or i in values for i in n.input):
    results=ReferenceEvaluator(n,opsets={'':m.opset_import[0].version}).run(None,{i:values[i] for i in n.input if i})
   else: continue
   for name,value in zip(n.output,results):
    if name: values[name]=np.asarray(value); tainted.add(name)
   fold_nodes.append(n)
  except Exception as e: raise RuntimeError(f'{n.name}: {e}') from e
 if not fold_nodes: break
 folded_names={o for n in fold_nodes for o in n.output if o}
 fold_ids={id(n) for n in fold_nodes}
 boundary={i for n in m.graph.node if id(n) not in fold_ids for i in n.input if i in folded_names}
 boundary.update(o.name for o in m.graph.output if o.name in folded_names)
 # Keep original output names while avoiding collisions with graph output names.
 rename={x:x+'_folded' for x in boundary if x not in {o.name for o in m.graph.output}}
 kept=[n for n in m.graph.node if id(n) not in fold_ids]
 for n in kept:
  for i,x in enumerate(n.input):
   if x in rename:n.input[i]=rename[x]
 for x in boundary: m.graph.initializer.append(numpy_helper.from_array(values[x],rename.get(x,x)))
 del m.graph.node[:];m.graph.node.extend(kept)
 # Drop nodes and initializers with no path to an output.
 needed={o.name for o in m.graph.output}; alive=[]
 for n in reversed(m.graph.node):
  if any(o in needed for o in n.output):alive.append(n);needed.update(n.input)
 del m.graph.node[:];m.graph.node.extend(reversed(alive))
 kept_init=[x for x in m.graph.initializer if x.name in needed]
 del m.graph.initializer[:];m.graph.initializer.extend(kept_init)
 print('pass',iteration,'folded',len(fold_nodes),'boundary',len(boundary))
else: raise RuntimeError('fold did not converge')
del m.graph.value_info[:]
m=shape_inference.infer_shapes(m,data_prop=True)
onnx.checker.check_model(m,full_check=True)
onnx.save(m,'/app/out/model_static.onnx')
PY
