Identify the packages required for the offline Rust toolchain described by `/app/channel.toml`.

Write `/app/answer.json` with exactly `targets` and `lock_digest`. The `targets` array must contain entries for `x86_64-unknown-linux-gnu` and `wasm32-unknown-unknown`, in that order. Each entry must contain `target` and `closure`. The host closure must contain cargo, rustc, rustfmt-preview, and host rust-std; the WASM closure must contain WASM rust-std. Sort each closure by name. Each record must have `name`, `version`, `source`, and `integrity`, taken respectively from the package name, version, xz URL, and xz hash in the manifest. Compute `lock_digest` as the SHA-256 hex of the UTF-8 JSON encoding of the targets array with sorted object keys and no whitespace.

Time limit: 30 minutes. Machine: 2 CPU cores, 2048 MB memory, no GPU, no internet access.
