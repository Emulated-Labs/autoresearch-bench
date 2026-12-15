Determine how detectron2's checkpoint name alignment handles three model variants. The manifests contain tensor shapes keyed by their state-dict names; apply `align_and_update_state_dicts` with `c2_conversion=False`.

Write `/app/out/alignment.json` as one JSON object keyed by variant filename without `.json`. For each variant that completes, give `status` as `"ok"`, `loaded` as an object mapping each shape-compatible matched model name to its checkpoint name, `shape_mismatch` as the sorted list of model names whose selected checkpoint tensor has a different shape, `model_unloaded` as the sorted list of model names not in `loaded`, and `ckpt_unused` as the sorted list of checkpoint names not in `loaded`'s values. For a variant that raises an ambiguity exception, give only `{"status":"ambiguous"}`. Do not treat the function's later reinsertion of unmatched checkpoint names as a successful match.

The checkpoint shape manifest is `/app/fixtures/checkpoint.json`, model manifests are in `/app/fixtures/variants/`, and the pinned implementation is `/app/c2_model_loading.py`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
