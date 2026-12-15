Determine the intended runtime package plan for Folio’s development bundle, which contains a package initialization cycle that breaks a native ESM theme-first consumer. Preserve the workspace’s public APIs and custom-theme behavior. Keep existing runtime behavior and exports, including the theme’s public helper export, and change only edges required by the repair. Do not change consumer import order, switch module systems, or combine packages.

The workspace is at `/app/repo`.

Write `/app/answer.json` as one JSON object with exactly four fields: `packages`, `ownership`, `public_edges`, and `build_order`. `packages` is the lexically sorted array of all workspace package names. `ownership` maps `normalizeTheme` to the package that should own its implementation. `public_edges` is an array of two-element arrays `[consumer, dependency]`, containing each direct runtime workspace-package dependency in the repaired plan, sorted lexically by consumer then dependency. Exclude declaration-only dependencies. `build_order` contains every package exactly once, dependencies before consumers; repeatedly choose the lexically smallest available package.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
