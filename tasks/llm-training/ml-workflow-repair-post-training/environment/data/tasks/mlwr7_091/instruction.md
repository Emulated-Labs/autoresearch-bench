Find the Sacred run corresponding to the release source that has the best validation result.

Write its directory name, which is also its `_id`, as a single newline-terminated line in `/app/answer.txt`. A run is eligible if its status is `COMPLETED` and the source paths recorded in `experiment.sources` correspond exactly to the tracked files under `src/` at Git tag `v1.3`. Each corresponding stored source file's content must have the same MD5 as the tag's file content. Ignore the recorded repository commit and dirty flag. Rank eligible runs by the last value of `val_acc` in `metrics.json`, highest first; break ties by earliest `start_time` in `run.json`.

The repository is at `/app/repo` and the Sacred file store is at `/app/runs`. Each `experiment.sources` entry contains a path relative to `/app/repo/src` and a stored-copy path relative to `/app/runs`.

For practice, `/app/practice/runs` is a separate store using tag `v0.9`; `/app/practice/expected.txt` gives its best eligible run by the same rule.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
