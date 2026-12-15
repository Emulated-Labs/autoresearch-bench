Ensure the Go client in `/app/project`, which links against a Rust C ABI, has consistent symbol identity across the library, header, and client in its release profile. Derive all names and hashes from generated files and exported symbols.

Write `/app/answer.json` as one JSON object with exactly the keys `profiles`, `mutated`, and `order`. `profiles` maps `dev` and `release` to objects with `symbols` and `header_sha256`. Each `symbols` is the sorted list of exported API names, and each hash is the lowercase SHA-256 of the generated header bytes. `mutated` has the same fields for the release build after changing its prefix in `abi.toml` to `edge_`. `order` lists `manifest`, `rust_library`, `c_header`, `go_consumer` in dependency order: the manifest precedes both generated artifacts, and both precede the consumer. Break ties alphabetically.

The project and build tools are provided at `/app/project`. Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
