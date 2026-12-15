#!/bin/bash
set -eu
python3 - <<'PY'
import json,logging
import mlflow.pyfunc
from mlflow.pyfunc.scoring_server import invocations
from mlflow.models.utils import _enforce_params_schema
from mlflow.utils.proto_json_utils import NumpyEncoder
from mlflow.exceptions import MlflowException
logging.disable(logging.CRITICAL)
model=mlflow.pyfunc.load_model('/app/model')
rows={x['id']:x['body'] for x in map(json.loads,open('/app/requests.jsonl'))}
with open('/app/out/params.jsonl','w') as out:
 for line in open('/app/server.log'):
  ident=line.split('request_id=')[1].split()[0]
  body=rows[ident]
  try:
   response=invocations(json.dumps(body),'application/json',model,model.metadata.get_input_schema())
   status=response.status
   params=_enforce_params_schema(body.get('params'),model.metadata.get_params_schema()) if status==200 else None
  except MlflowException:
   status=400;params=None
  out.write(json.dumps({'id':ident,'status':status,'params':params},cls=NumpyEncoder)+'\n')
PY
