Ledgerline uses rusqlite and SQLx against the same SQLite database. The workspace has a stale lockfile after a rusqlite upgrade. Resolve the native library collision while retaining a bundled SQLite with JSONB, and record the resulting registry package graph.

The command-line application provides `migrate`, `import`, `report`, and `doctor` operations; `examples/sample.csv` is a small input. The vendored crate sources make dependency resolution possible without network access.
