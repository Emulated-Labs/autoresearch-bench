import numpy as np
import onnxruntime as ort
from fastapi import FastAPI
from fastapi.responses import JSONResponse

app=FastAPI()
options=ort.SessionOptions()
options.intra_op_num_threads=1
session=ort.InferenceSession('/app/model.onnx', providers=['CPUExecutionProvider'], sess_options=options)

def shape(x):
    if not isinstance(x,list): return ()
    if not x: return (0,)
    s=shape(x[0])
    for item in x[1:]:
        if shape(item)!=s: raise ValueError('ragged')
    return (len(x),)+s

def integral(x):
    if isinstance(x,list): return all(integral(y) for y in x)
    return type(x) in (int,float) and int(x)==x

def admit(ids,mask):
    try: a,b=shape(ids),shape(mask)
    except ValueError: return 400,'bad_json_shape'
    if len(a)==1: ids=[ids];a=(1,)+a
    if len(b)==1: mask=[mask];b=(1,)+b
    if a!=b: return 400,'mask_mismatch'
    if len(a)>=2 and a[0]>8: return 413,'batch_too_large'
    if len(a)>=2 and a[1]>32: return 413,'seq_too_long'
    if not integral(ids) or not integral(mask): return 422,'dtype'
    if len(a)!=2 or 0 in a: return 422,'rank'
    feeds={'input_ids':np.asarray(ids,dtype=np.int64),'attention_mask':np.asarray(mask,dtype=np.int64)}
    logits=session.run(None,feeds)[0]
    return 200,':'.join(str(int(x)) for x in np.argmax(logits,axis=1))

@app.post('/predict')
def predict(body:dict):
    status,result=admit(body['input_ids'],body['attention_mask'])
    return JSONResponse(status_code=status,content={'reason_or_label':result})
