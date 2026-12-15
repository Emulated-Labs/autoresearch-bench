# Tensor conversion provenance

Compare a GGUF export against a safetensors release. The result identifies tensors whose values differ. A solution reads both containers, maps their names, and compares their elements.
