Determine why the reef macro works in the workspace but cannot be compiled from its published archive. Use the workspace at `/app/workspace`. The consumer uses the workspace dependency, not an installed archive.

Write exactly one JSON object to `/app/answer.json` with these fields: `members`, a lexicographically sorted array of paths reported by `cargo package --list --offline` for `reef-macro`, relative to its package root; `input`, the workspace-relative path of the file read by the macro's `include_str!`; `sha256`, the lowercase hexadecimal SHA-256 of that file's bytes; and `output`, the consumer's standard output with its final newline removed. Do not include other fields. Paths use forward slashes. The archive listing includes Cargo-generated files; report them as listed.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
