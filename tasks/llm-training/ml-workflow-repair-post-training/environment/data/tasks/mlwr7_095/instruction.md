Convert the weight FakeQuantize nodes in the supplied OpenVINO model into explicit integer tables.

Write `/app/out/layers.json` as one JSON array of consumer friendly names in lexicographic order, and `/app/out/int8.npz` as a NumPy archive with exactly three arrays per name: `<name>.q`, `<name>.scale`, and `<name>.zp`. The q array must have the weight shape and dtype int8; scale and zp must be one-dimensional float32 arrays in flattened broadcast-range order. Match q exactly and scale and zp within absolute error 1e-7. Include only Convolution and MatMul nodes whose second input is a FakeQuantize fed by a Constant or by a Convert directly fed by a Constant. Use the arithmetic in `/app/SPEC.md`, evaluating it in float64 before casting the output arrays.

The model is `/app/model.xml` and `/app/model.bin`. A small example IR is in `/app/practice/`. OpenVINO and NumPy are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
