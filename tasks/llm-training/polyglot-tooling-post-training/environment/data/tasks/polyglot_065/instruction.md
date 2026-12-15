Repair the diagnostics workspace’s mixed Cargo compatibility and packaging metadata, then produce a release plan following the repository’s release policy. Preserve all dependencies and publication choices.

The repository and policy are in `/app/repo`; use the policy’s compatibility and release requirements.

Write exactly one JSON object to `/app/answer.json`, with four keys: `packages`, `ownership`, `public_edges`, and `build_order`. `packages` is an array sorted by package name, containing objects with `name`, `edition`, `rust_version` (strings), and `publish` (boolean). `ownership` maps each package name to an object whose keys are `version`, `edition`, `rust-version`, `license`, `repository`, `homepage`, `readme`, `description`, and `lints`; each value is `workspace`, `local`, or `none` according to where that setting belongs after repair. `public_edges` is a lexically sorted array of `[dependent, dependency]` pairs. `build_order` contains public package names in dependency-first order, selecting the lexically smallest available name at each step. No other fields or candidates are permitted.

Rust 1.64 is in `/opt/rust-1.64/bin`. Time limit: 30 minutes. Machine: 4 CPU cores, 8 GiB memory, no GPU, no internet access.
