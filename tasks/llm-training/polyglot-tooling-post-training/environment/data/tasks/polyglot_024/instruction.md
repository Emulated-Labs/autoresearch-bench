Derive the build topology for the Salt workspace and its generated contract.

The checkout is at `/app/salt`. Workspaces are packages directly under `packages/` and `tooling/`, plus `docs` and `site`. The manifest is `/app/salt/contract.json`.

Write `/app/answer.json` as a JSON object with exactly `packages`, `ownership`, `public_edges`, and `build_order`. `packages` is the sorted list of workspace names. `ownership` is a sorted list of `[output, task]` pairs from the contract manifest. `public_edges` is the sorted list of distinct `[prerequisite, consumer]` pairs: include each dependency on another workspace from `dependencies`, and each producer-to-consumer dependency in the contract manifest. Name workspace build tasks `<workspace>:build`. `build_order` contains every workspace build and producer task, selecting the lexically smallest ready task at each step. Sort strings by Unicode code point.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
