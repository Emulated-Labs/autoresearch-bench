Recover the module dependency closures for the consumers in /app/consumers using the module archives in /app/proxy and Go's version selection rules. The offline proxy has incomplete version metadata; archives are complete snapshots, while supplied proxy metadata may be missing or stale. Do not use direct source downloads or disable checksum verification.

Write /app/answer.json as a JSON object with keys "targets" and "lock_digest". The targets array must contain one object per consumer, sorted by consumer directory name. Each object must have "target" set to that name and "closure" containing exactly the selected dependency modules, excluding the consumer itself. Sort each closure by module path. Each closure object must contain "name" (module path), "version", "source" (the archive's path relative to /app/proxy), and "integrity" (the Go h1 checksum of the module zip).

For lock_digest, serialize the targets array as UTF-8 JSON with keys sorted, no whitespace, and non-ASCII characters unescaped, then prefix its lowercase SHA-256 hex digest with "sha256:".

The Go toolchain is installed, and /app/work is writable. Time limit: 30 minutes. Machine: 2 CPU cores, 2048 MB memory, no GPU; no internet access.
