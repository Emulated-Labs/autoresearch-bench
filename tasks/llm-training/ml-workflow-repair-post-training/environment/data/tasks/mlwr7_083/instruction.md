Materialize the attention prefixes from the projected prefix encoder checkpoint for an inference engine that consumes separate key and value tensors.

Write `/app/out/prefix.safetensors` containing exactly `layer.<i>.key` and `layer.<i>.value` for every zero-based layer. Each tensor must be float32 with shape `[num_key_value_heads, num_virtual_tokens, head_dim]`, where `head_dim = hidden_size / num_attention_heads` from the base config. Values must be within absolute error 1e-5 of the encoder output. Apply the checkpoint's embedding, first linear layer, tanh, and second linear layer to virtual token indices in ascending order. Interpret the result as `[num_virtual_tokens, num_layers * 2, num_key_value_heads, head_dim]`; each layer's even slice is its key and the following odd slice its value, transposed to the stated shape.

The checkpoint, adapter config and upstream encoder source are in `/app/adapter/`; the base config is `/app/base/config.json`. The checkpoint is a PyTorch state dict and the adapter's explicit `token_dim` is the KV width. PyTorch and safetensors are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8192 MB RAM, no GPU, no internet access.
