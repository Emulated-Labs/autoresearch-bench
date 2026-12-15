# Prefix materialization

A projected prefix encoder provides continuous attention state for a grouped-query model. The task is to materialize its output into the engine's per-layer key/value layout. The checkpoint is a small, synthetically optimized instance of the PEFT encoder with an explicitly configured KV-width token dimension; it is not a trained language model adapter. The base configuration supplies the attention geometry. A solution loads the state dictionary, applies the two affine maps with tanh, and rearranges the output axes.
