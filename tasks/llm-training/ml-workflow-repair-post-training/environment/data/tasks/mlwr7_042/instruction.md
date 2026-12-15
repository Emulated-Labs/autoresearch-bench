Port the supplied MLX encoder checkpoint to the matching PyTorch encoder. Convolutions use different kernel layouts and attention uses different projection packing.

Write `/app/out/model.safetensors`, containing the float32 state dictionary for `Encoder` in `/app/torch_model.py`. It must load with `strict=True`. Each tensor must match the corresponding checkpoint tensor after conversion to absolute error at most 1e-6. Do not include the position table, which is a nonpersistent buffer. The encoder's outputs for inputs with 25 or 31 frames must agree with the corresponding MLX encoder to absolute error at most 1e-4.

The checkpoint is `/app/weights.npz`; `/app/feats.npy` contains channels-last inputs and `/app/ref_out.npy` contains their outputs. The layout conventions are in `/app/SPEC.md`. A smaller example is in `/app/practice/`. Python, NumPy, PyTorch and safetensors are available.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
