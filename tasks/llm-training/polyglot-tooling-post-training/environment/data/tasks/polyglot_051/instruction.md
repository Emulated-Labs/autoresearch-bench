Determine the inventory of the Strata release that would result if command completions and documentation were generated from the current release command graph, with both providers enabled, before assembly. Preserve the runtime command graph and all release contents other than the regenerated assets.

The current source and release assembly are in `/app`. The existing release archive contains stale command completions and documentation. Use the existing toolchain and the canonical provider order from the release metadata.

Write exactly one JSON object to `/app/answer.json` with keys `entries` and `metadata_sha256`. `entries` is ordered by path and contains every archive member. Each entry has `path`, `type` (`file` or `symlink`), and `mode` (four octal digits as a string). Files also have `sha256` of their bytes; files under `bin/` additionally have `exports`, a list containing their basename. Symlinks have `target`. `metadata_sha256` is the SHA-256 of `share/strata/release.json`. Use lowercase hexadecimal digests and no extra fields or members.

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB memory, no GPU, no internet access.
