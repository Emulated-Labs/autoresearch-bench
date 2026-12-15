Repair the offline Go toolchain selection failure in the backup control-plane workspace by changing only the inconsistent toolchain directive. Use the installed Go toolchain, which is the only approved one. Preserve all language requirements and module dependencies, and keep every module independently buildable offline.

The repository and toolchain policy are in `/app/repo`.

Write `/app/answer.json` as one JSON object with `targets` and `lock_digest`. `targets` must contain every module in `/app/repo`, sorted by module path. Each target must have `name` (its module path) and `closure`: the target and all transitively required local modules, sorted by module path. Each closure record must contain `name` (module path), `version` (`v0.1.0`), `source` (module directory relative to `/app/repo`), and `integrity` (`sha256:` followed by the lowercase SHA-256 of that module’s repaired `go.mod` bytes). Do not include duplicate records or extra fields. Compute `lock_digest` as `sha256:` plus the lowercase SHA-256 of the UTF-8 JSON serialization of `targets`, using lexicographically sorted keys, no whitespace, and ASCII escaping enabled.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, and no internet access.
