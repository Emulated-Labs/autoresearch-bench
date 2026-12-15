Combine two Orbax checkpoint parameter trees according to the transplant plan.

Write an Orbax StandardCheckpointer checkpoint at `/app/out/ckpt`, restorable without a target. In `/app/ckpt_a` and `/app/ckpt_b`, use the numerically largest step containing a `COMMITTED` file. Paths are slash-separated dictionary keys. `/app/plan.json` contains rules with `dest`, `src` and `src_path`, and `drop` prefixes. `/app/target_shapes.json` maps destination leaf paths to required shapes.

Candidates are A's leaf paths plus each rule's matching source leaf paths with the source prefix replaced by the destination prefix. For each candidate, use the rule with the longest matching destination prefix, replacing that prefix with its source prefix to locate the source leaf. Without a matching rule use A at the same path. If the selected leaf is missing or its shape differs from the required shape, use A at the destination path; omit it if A lacks that leaf. Remove paths under drop prefixes last. Prefixes match whole components. Preserve leaf values and dtypes exactly. The shape map includes all candidates surviving dropping.

Python, JAX, Flax and Orbax are installed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
