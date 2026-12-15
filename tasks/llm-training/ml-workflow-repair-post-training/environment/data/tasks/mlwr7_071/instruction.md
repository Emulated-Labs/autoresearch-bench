Specialize the two-layer ONNX transformer in `/app/model.onnx` to fixed input shapes and fold its shape-derived computation chains.

Write `/app/out/model_static.onnx`. Set both `input_ids` and `attention_mask` to shape `[1, 64]`. Apply the folding and pruning rules in `/app/SPEC.md`, preserving graph outputs and model behavior. Clear and re-infer `value_info` with ONNX shape inference. The output must be a self-contained ONNX model with the original opset and parameters, and must agree with the original within absolute and relative tolerance 1e-5 for integer token IDs in `[0, 511]` and binary masks.

A small example is provided at `/app/practice/chain.onnx`. ONNX and ONNX Runtime are installed; no third-party simplifier is available. The original model contains empty cache tensors; disable ONNX Runtime graph optimization when running it.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
