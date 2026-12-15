#!/bin/bash
set -eu
mkdir -p /app/out
python3 - <<'PY'
import openvino as ov
import numpy as np, json
m=ov.Core().read_model('/app/model.xml')
items={}
for layer in m.get_ordered_ops():
    if layer.get_type_name() not in ('Convolution','MatMul'):
        continue
    fq=layer.input_value(1).get_node()
    if fq.get_type_name() != 'FakeQuantize': continue
    source=fq.input_value(0).get_node()
    if source.get_type_name() == 'Convert': source=source.input_value(0).get_node()
    if source.get_type_name() != 'Constant': continue
    x=np.asarray(source.get_data(),dtype=np.float64)
    if fq.input_value(0).get_node().get_type_name()=='Convert':
        # Convert is to f32 in this model.
        x=x.astype(np.float32).astype(np.float64)
    il,ih,ol,oh=[np.asarray(fq.input_value(i).get_node().get_data(),dtype=np.float64) for i in range(1,5)]
    levels=fq.get_attributes()['levels']; offset=128 if levels==256 else 127
    q=(np.rint((np.clip(x,il,ih)-il)/(ih-il)*(levels-1))-offset).astype(np.int8)
    scale=(oh-ol)/(levels-1)
    zp=-offset-ol/scale
    name=layer.get_friendly_name()
    items[name+'.q']=q
    items[name+'.scale']=scale.astype(np.float32).reshape(-1)
    items[name+'.zp']=zp.astype(np.float32).reshape(-1)
np.savez('/app/out/int8.npz',**items)
with open('/app/out/layers.json','w') as f: json.dump(sorted(k[:-2] for k in items if k.endswith('.q')),f)
PY
