A distributed training run accumulated four micro-batches per optimizer step. Reconstruct which steps applied unsynchronized final gradients and how much communication was wasted.

Write `/app/out/ddp_sync.json` as one JSON object with exactly `divergent_steps` (sorted integer array) and `wasted_bytes` (integer). Follow `/app/SPEC.md` for the ledger semantics and count only the common complete prefix. The rank ledgers, bucket descriptions and crash boundary are in `/app/run/`; a smaller instance is in `/app/practice/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
