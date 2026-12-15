Determine the effective inference parameters for the recorded MLflow scoring requests. The model was served with MLflow 2.17.2; all requests use JSON and target `/invocations`.

Write `/app/out/params.jsonl`, with one JSON object per line in the order of `/app/server.log`. Each object has exactly `id`, `status`, and `params`: the request ID, the HTTP status (200 or 400), and the complete effective parameter object passed to the model on success, or null on failure. Values and JSON types must match the server's parameter resolution exactly. Unknown parameter keys are ignored. Match requests to IDs using `/app/requests.jsonl`, whose lines contain `id` and `body`; the file is not in log order. The requests' input data are valid whenever the body has exactly one scoring-format key.

The model and its signature are in `/app/model/`. MLflow 2.17.2 and its scoring server are installed locally.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
