Determine the intended release plan for all packages in the Relay workspace, where local links currently hide incompatible published dependency ranges. Follow the policy in `/app/workspace/RELEASE.md`.

The repository is at `/app/workspace`.

Write exactly one JSON object to `/app/answer.json` with four fields: `packages`, `ownership`, `public_edges`, and `build_order`. `packages` is an array of objects with `name` and `version`, sorted by name. `ownership` maps each package name to its team. `public_edges` is an array of objects with `from`, `to`, `kind`, and `range`, sorted lexically by from, then to, then kind. Each edge represents an internal dependency or peer dependency, with kind `dependencies` or `peerDependencies` and its intended published range. `build_order` is an array of every package name, with prerequisites before dependents; at each step choose the lexically smallest package whose prerequisites have already been placed. No other fields or entries belong in the object.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
