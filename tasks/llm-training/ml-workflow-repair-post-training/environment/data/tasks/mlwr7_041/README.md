# Reward checkpoint selection

Reconstruct a checkpoint comparison from per-pair rewards and training state. Repeated pair IDs must be deduplicated in input order before calculating the stated metrics. The selected checkpoint is determined from full-precision metrics, while the output reports rounded values. The reference implementation reads the input files, computes stable logistic losses and writes the result.
