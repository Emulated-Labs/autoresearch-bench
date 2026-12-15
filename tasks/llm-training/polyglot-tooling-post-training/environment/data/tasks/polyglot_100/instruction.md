Determine a reproducible registry and its input provenance for the supplied snapshot, since the channel-mark generator assigns command IDs in filesystem order.

The repository is at `/app/channel-mark`. Descriptors are JSON files under `commands/`; the current generator and generated registry are included for context. Names are unique among enabled descriptors, and dependencies refer to enabled names.

Write `/app/answer.json` as one JSON object with exactly `commands` and `inputs`. `commands` is an array of objects with exactly `id`, `name`, `owner`, `summary`, and `digest`. Use enabled descriptors only. Order them by repeatedly taking the lexicographically smallest name whose `requires` names have already been placed; assign zero-based IDs in that order. `inputs` is an object mapping each enabled command name to an array of paths relative to `/app/channel-mark`. Include that descriptor and every enabled descriptor reachable through its transitive `requires`, with no duplicates, sorted lexicographically by path. Include no disabled descriptors. For each command, `digest` is the lowercase SHA-256 hex digest of the raw contents of its `inputs` files concatenated in their listed order.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
