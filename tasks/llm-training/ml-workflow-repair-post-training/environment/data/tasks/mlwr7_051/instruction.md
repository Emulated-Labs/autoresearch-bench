Reconcile existing Luigi training outputs with the current sweep: identify matching outputs, orphan outputs and missing current tasks.

Write `/app/out/report.json` as a JSON object with exactly three fields: `mapped`, `orphans`, and `gaps`. `mapped` maps each current output filename that exists, including `.json`, to an object with exactly `lr`, `depth`, and `seed` and their YAML values. `orphans` is the sorted array of output filenames not produced by the current grid; `gaps` is the sorted array of filenames for current tasks without outputs. JSON object key order is immaterial.

The grid is the Cartesian product of its `lr`, `depth`, and `seed` arrays, with the single `workers` value. Construct `TrainModel` directly for each combination; its Luigi `task_id` plus `.json` is the filename. For example, a grid with two learning rates, one depth and two seeds describes four tasks. A filename in both the grid and output directory goes in `mapped`; one only in the directory goes in `orphans`; one only in the grid goes in `gaps`. The `workers` parameter is insignificant to the ID.

Read `/app/pipeline/tasks.py`, `/app/sweep_current.yaml`, and the filenames in `/app/outputs/`. Luigi and PyYAML are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
