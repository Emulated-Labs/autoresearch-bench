Recover the complete dependency graphs for the CLI and report consumers from the merged manifests and offline pnpm store. The workspace includes both dependency upgrades, but its lockfile has lost part of the resolved graph. Resolve the merged manifests without changing their constraints.

Write `/app/answer.json` as one JSON object with a `cases` array. Include cases `cli` and `report`, in that order. Each case must have `case` and `packages` fields. Each `packages` array must contain every reachable non-workspace package, including optional dependencies, once per name and version, sorted by name then version. Each package object must contain only `name`, `version`, `source`, and `integrity`. Use the exact resolved version, `npm` for `source`, and the lockfile's integrity string.

The workspace is `/app/repo`; its branch changes are under `branches/`. pnpm 9.15.4 and the offline store at `/app/store` are provided.

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB memory, no GPU, no internet access.
