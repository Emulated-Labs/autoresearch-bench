# Checkpoint trace reconstruction

Recover the checkpoint partition from per-step recomputation in recorded PyTorch profiler events. A solution can locate the step and backward spans, count linear operations after the boundary, then invert the chunk-size rule with its specified tie breaking.
