Reconstruct the responses to a model server's request log after a client upgrade. Apply its ordered admission rules and run the classifier for admitted requests.

Write `/app/out/outcomes.csv` as UTF-8 CSV with header `request_id,status,reason_or_label`, then one row per line of `/app/requests.jsonl` in the same order. Each JSON line contains `request_id`, `input_ids`, and `attention_mask`. The status is a decimal HTTP status; the last field is the exact reason or label sequence defined in `/app/SPEC.md`.

The service implementation is `/app/server/app.py`, its limits are in `/app/server/config.yaml`, and its ONNX model is `/app/model.onnx`. ONNX Runtime and Python are installed. Follow `/app/SPEC.md` for shapes, precedence, casting, and labels.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
