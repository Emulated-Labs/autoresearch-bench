Plan an independent release of the SDK workspace after the changes in `/app/changes.json`. A source-unchanged package may also require a release when its internal dependency version changes.

Use the source snapshot at `/app/sdk` and follow the release policy and output schema in `/app/POLICY.md`.

Write `/app/answer.json` as one JSON object with exactly `packages`, `ownership`, `public_edges`, and `build_order`. Include the complete workspace, including unchanged packages and edges.

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB memory, no GPU, no internet access.
