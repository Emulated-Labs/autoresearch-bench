import onnx, numpy as np
from onnx import helper, numpy_helper, TensorProto
m=onnx.load('/build/model.onnx')
g=m.graph
names=['/gpt_neox/layers.1/Add_1_output_0']
needed=set(names); selected=[]
for n in reversed(g.node):
    if any(o in needed for o in n.output):
        selected.append(n); needed.update(n.input)
selected.reverse()
initializers=[x for x in g.initializer if x.name in needed]
inputs=[x for x in g.input if x.name in needed and x.name in ('input_ids','attention_mask')]
for i in g.input:
    if i.name not in needed or i.name in ('input_ids','attention_mask'): continue
    if i.name=='position_ids': a=np.arange(64,dtype=np.int64).reshape(1,64)
    elif i.name.startswith('past_key_values.'): a=np.empty((1,8,0,64),dtype=np.float32)
    else: raise ValueError(i.name)
    initializers.append(numpy_helper.from_array(a,i.name))
# Keep a compact token vocabulary and store one matrix in half precision.
for index,t in enumerate(initializers):
    if t.name=='gpt_neox.embed_in.weight':
        initializers[index]=numpy_helper.from_array(numpy_helper.to_array(t)[:512].copy(),t.name)
    elif t.name=='onnx::MatMul_1825':
        initializers[index]=numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16),t.name+'_half')
        selected.insert(0,helper.make_node('Cast',[t.name+'_half'],[t.name],to=TensorProto.FLOAT))
graph=helper.make_graph(selected,'two-layer',inputs,[helper.make_tensor_value_info(names[0],TensorProto.FLOAT,['batch_size','sequence_length',512])],initializers)
m.graph.CopyFrom(graph)
onnx.checker.check_model(m)
onnx.save(m,'/build/input.onnx')
# A compact companion graph with the same shape pattern.
x=helper.make_tensor_value_info('x',TensorProto.FLOAT,['batch',64])
y=helper.make_tensor_value_info('y',TensorProto.FLOAT,['batch',64])
nodes=[helper.make_node('Shape',['x'],['shape']),helper.make_node('Gather',['shape','axis'],['batch']),helper.make_node('Unsqueeze',['batch','axes'],['batch_vec']),helper.make_node('Concat',['batch_vec','tail'],['target'],axis=0),helper.make_node('Reshape',['x','target'],['y'])]
init=[numpy_helper.from_array(np.array(0,dtype=np.int64),'axis'),numpy_helper.from_array(np.array([0],dtype=np.int64),'axes'),numpy_helper.from_array(np.array([64],dtype=np.int64),'tail')]
practice=helper.make_model(helper.make_graph(nodes,'practice',[x],[y],init),opset_imports=[helper.make_opsetid('',14)],ir_version=10)
onnx.save(practice,'/build/chain.onnx')
