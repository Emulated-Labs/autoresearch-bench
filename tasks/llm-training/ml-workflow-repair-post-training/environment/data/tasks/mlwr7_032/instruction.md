Recover activation-checkpoint segment counts from five CPU profiler traces of a 12-block model, with two linear calls per block.

Write `/app/out/segments.json` as one JSON object mapping each `run_1` through `run_5` to an integer, with no other fields; the file must be at most 1024 bytes. For each run, consider only events starting within a `ProfilerStep#N` span. A linear call is recomputation if its `aten::linear` event starts at or after the start of that step's `Backward` span. Count recomputations separately for each step; use the most frequent count, breaking count ties toward the smaller count.

For a segment count s from 1 through 12, split 12 blocks into s consecutive chunks: the first s-1 each have size 12 // s and the last takes the remainder. Every chunk except the last is recomputed once. Report the smallest s whose expected number of recomputed linear calls matches the selected count. Each trace has a match.

The Chrome-format traces are in `/app/traces/`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
