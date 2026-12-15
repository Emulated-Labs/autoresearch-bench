Reconstruct the published report inventory from the recorded Go test events. The existing collector loses retry history and is not a reliable source for the release totals.

The recorded streams are in `/app/corpus/`. The Go project in `/app/pulse/` contains the existing collector and report tooling. The release format is specified in `/app/FORMAT.md`.

Write exactly one JSON object to `/app/answer.json`: the canonical release inventory defined in `/app/FORMAT.md`. It identifies the normalized attempt ledger, JSON and JUnit reports, provenance manifest, and checksum file by their content hashes. Follow the format's ordering, byte serialization, deduplication, retry, cancellation, duration, and status rules exactly. Do not include additional entries or fields.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
