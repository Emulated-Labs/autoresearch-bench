Training runs may consume a batch only if its validation history permitted it at the run's start. Determine the gate decision for every run in `/app/runs.jsonl`.

Write `/app/out/gate.csv` as UTF-8 CSV of at most 65536 bytes, with header `run_id,status,batch_id,reason`, one row per run sorted by `run_id`. For an allowed run use `ok` and empty batch_id and reason. Otherwise use `blocked`, the first blocking batch in the run's `batches` order, and its reason: `no_validation` or `critical_failure`.

Only results whose `suite_name` is `wine_train` count. For each batch, use its latest `meta.run_id.run_time` at or before `started_at`, comparing UTC instants and applying offsets. A batch without such a result blocks with `no_validation`. A result blocks with `critical_failure` if any unsuccessful expectation has `expectation_config.meta.severity` equal to `critical`; warning failures do not block. Governing timestamps for a batch are distinct.

The GX checkpoint result archive is in `/app/gx/results/`; its batch ID is in `meta.active_batch_definition.batch_identifiers.batch_id`. Source batches are in `/app/gx/batches/`; Great Expectations is installed. A separate example with its expected output is in `/app/practice/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB memory, no GPU, no internet access.
