Resolve the data version recorded for each training run in the lakeFS repository `train-data`.

Write `/app/out/resolved.csv` as UTF-8 CSV with header `run_id,commit_id,checksum,status` and one row per run, sorted by run_id. Use the full commit ID and the lakeFS object checksum of `train/data.parquet`. Leave both fields empty for an `ambiguous` or `missing` result; otherwise status is `ok`.

Resolve a bare branch to the latest commit on its first-parent history whose creation time is at or before the run's start. Resolve branch expressions from the current branch head. A tag or commit prefix identifies its commit regardless of start time; a prefix matching multiple commits reachable through parents from any branch or tag is ambiguous. Apply suffixes left to right: `~n` follows the first parent n times, and `^n` selects parent n (with `^0` selecting the commit itself). A nonexistent ref, parent, earlier branch commit, or training object is missing. Names take precedence over prefixes.

Records are in `/app/runs.csv`; `started_at` is Unix seconds. Run `start-lakefs`, then use `lakectl -c /app/lakectl.yaml` or the API at `http://127.0.0.1:8000`. `/app/SPEC.md` has practice examples.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB memory, no GPU, no internet access.
