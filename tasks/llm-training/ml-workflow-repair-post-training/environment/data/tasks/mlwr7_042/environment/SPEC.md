# Checkpoint layout

The keys are the flattened MLX parameter tree. MLX Conv1d weights have shape `[out_channels, kernel_size, in_channels]`; PyTorch Conv1d weights have shape `[out_channels, in_channels, kernel_size]`. Both frameworks store linear weights as `[out_features, in_features]`.

Each MLX attention has separate `query_proj`, `key_proj`, and `value_proj` weights and biases. PyTorch `MultiheadAttention` packs them in query, key, value order along axis 0 into `in_proj_weight` and `in_proj_bias`. The `out_proj` and all other parameter names match. The checkpoint's `position` array is the sinusoidal position table, reconstructed by the PyTorch module and not included in its state dictionary.
