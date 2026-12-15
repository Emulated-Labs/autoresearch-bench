# Static shape chains

Specialize an ONNX transformer graph for a fixed input size. The graph is the first two layers of the Pythia-70m ONNX export, with empty caches and fixed positions supplied as initializers. The vocabulary is restricted to the first 512 tokens, and one weight matrix is stored in half precision and cast to float for computation. It retains data-dependent attention and embedding operations. The supplied solution propagates known shapes and evaluates shape-derived operations, iterating shape inference until no more can be folded.
