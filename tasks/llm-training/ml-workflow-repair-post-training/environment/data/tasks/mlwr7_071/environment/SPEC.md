# Folding rule

Starting with the input dimensions fixed, infer tensor shapes. A shape-derived value is the output of `Shape` or `Size` applied to a tensor whose dimensions are all known, or the output of an operator whose nonempty inputs are all initializers or shape-derived values and at least one is shape-derived. Treat all outputs of such an operator as shape-derived. Repeat inference and folding until no further values qualify.

Evaluate shape-derived values using ONNX semantics. For each such value consumed by a node that is not removed, create an initializer containing the value with the name formed by appending `_folded` to its original name, preserving its element type and dimensions, and replace that input with the new name. If a shape-derived value is a graph output, preserve its original name instead. Remove the folded nodes, then remove nodes and initializers with no path to a graph output. Do not change other nodes, initializers, or graph output names. Infer value information anew.

For `/app/practice/chain.onnx`, after fixing `x` to `[1, 64]`, the Reshape target is an int64 initializer `target_folded` with shape `[2]` and values `[1, 64]`.
