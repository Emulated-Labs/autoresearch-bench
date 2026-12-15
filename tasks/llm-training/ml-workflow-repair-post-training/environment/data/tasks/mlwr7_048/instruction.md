Replay an OpenVINO Model Server request stream and count serving, reloads, and rejections per model.

Write `/app/out/ovms_replay.csv` as UTF-8 CSV with header `model,served,reloads,rejected` and one row for each configured model in ascending name order. Counts are decimal integers; served includes requests that cause a reload.

Process `/app/requests.jsonl` in order, maintaining independent current shapes. Each line has `model` and `shape` (an array of positive integer dimensions). The starting shape is the Parameter shape in that model's IR XML. For `shape: auto`, a different shape causes one reload and is served. For a fixed shape, dimensions must match its integers or inclusive ranges; accepted requests do not reload. For `batch_size: auto`, only the first dimension may differ from the IR shape; a valid changed batch causes one reload. Reject invalid requests without changing state. All requests have the correct rank and refer to configured models.

The configuration and IRs are under `/app/ovms/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
