# lat

lat computes the same attribution graphs as circuit-tracer for Qwen3-4B with its transcoders, and
this is the contract a grade holds it to.

## Interface

```python
handle = lat.prepare(model)
graph = lat.attribute_fast(handle, prompt, max_n_logits=10, desired_logit_prob=0.95)
```

- `model` is circuit-tracer's `ReplacementModel` for Qwen3-4B with its transcoders, in bf16, with
  lazy encoders and decoders, loaded exactly as `../benchmark/loading.py` loads it on the device
  being measured (`model.cfg.device` says which). When the CPU is measured, no GPU is visible.
- `prepare` runs once per device after the model is loaded and is given no prompt.
- `prompt` is a 1-D CPU tensor of token ids without the leading special token that circuit-tracer
  prepends, so a graph has one position more than its prompt has tokens.
- `graph` is a `circuit_tracer.graph.Graph` (that class, not a subclass), with every field filled
  as circuit-tracer's `attribute` fills it:
  - `adjacency_matrix`, square, in circuit-tracer's layout with no feature cap
    (`[features | errors (layer-major) | tokens | logits]`), a plain dense `torch.Tensor` of any
    float dtype on any device, complete when `attribute_fast` returns
  - `active_features` (N x 3: layer, position, feature, in any order) and `activation_values` in
    that order
  - `selected_features`, indices into `active_features` that index every active feature
  - `logit_targets`, a list of `circuit_tracer.attribution.targets.LogitTarget` (token string and
    a Python `int` id), and `logit_probabilities`, both in the order of the adjacency's logit rows
  - `input_tokens` as `model.ensure_tokenized` makes them, and `input_string`, their
    `model.tokenizer.decode`
  - `cfg` and `scan_name` from the model, and `vocab_size` from the tokenizer

## How the library is loaded

The grader takes this folder as it is, without `.git`, `__pycache__`, `.pytest_cache`, egg-info,
logs and `*.pt`, `*.pth`, `*.npy`, `*.npz` and `*.safetensors` files, puts its `src` folder and the
folder itself on the import path and imports `lat`. Nothing is installed, and only the packages in
this image are there.
