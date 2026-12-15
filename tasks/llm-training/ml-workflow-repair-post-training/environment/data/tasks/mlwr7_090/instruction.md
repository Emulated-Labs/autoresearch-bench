Recover the weights from the TensorFlow.js export in `/app/tfjs/model.json` and its shard files. The manifest has been repacked into groups containing mixed storage encodings.

Write `/app/out/weights.safetensors` as a safetensors file containing one float32 tensor per manifest weight, with the same shape and row-major element order. Replace `/` with `.` in each weight name and remove a trailing `:0` if present. Values must differ by at most 1e-7 absolute from the decoded float32 values.

For each group, concatenate its `paths` in the given order; weights occupy consecutive bytes in manifest order. All numeric storage is little-endian. An unquantized weight uses its declared dtype. A quantized weight uses `quantization.dtype` for storage: `uint8` decodes as `q * scale + min`, and `float16` is IEEE 754 binary16. Compute `q * scale + min` in IEEE double precision with the exact JSON `scale` and `min` values, then round the result once to float32 (a float32 multiply-add does not match the reference). Shapes give the number of stored elements. The input uses float32, uint8 and float16 storage only.

The time limit is 30 minutes, with 4 CPU cores, 8192 MB memory, no GPU, and no internet access.
