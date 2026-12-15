In `/app/ledgerline`, find the compatible SQLx release available offline so both clients share one bundled SQLite library with JSONB support. Keep rusqlite at its declared version and bundled feature, retain the existing lockfile's other versions where Cargo can, and use `cargo update --offline` after changing the SQLx version. The resulting application must migrate a database, import entries and report totals using JSONB.

The ledgerline workspace has conflicting SQLite native dependencies after a rusqlite upgrade.

Write `/app/answer.json` as one JSON object containing `cases`, an array with one case object. Its `case` is `linux-default`, and its `packages` array contains every registry-sourced package in the resolved Cargo.lock, including packages for other targets. Each package object has `name`, `version`, `source` and `integrity` fields copied from the lockfile's name, version, source and checksum. Sort packages by name, then version, then source, all lexicographically; include no workspace packages or additional fields.

Offline crate sources are at `/opt/crates/vendor`. Time limit: 30 minutes. Machine: 2 CPU cores, 4 GB memory, no GPU, no internet access.
