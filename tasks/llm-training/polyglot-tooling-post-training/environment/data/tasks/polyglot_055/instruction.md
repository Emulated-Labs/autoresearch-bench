Repair the release staging in `/app/lantern`, then build `/app/lantern` using its release script and derive the canonical inventory. Both commands must be executable in the archive under their existing names, all other entries and their contents must remain unchanged, and archive metadata must remain deterministic.

The Lantern Linux release builds both commands, but its installed credential-backed scan fails. The repository and installation fixture are in `/app/lantern`.

Write exactly one JSON object to `/app/answer.json` with keys `entries` and `metadata_sha256`. `entries` must be ordered by archive member path and contain one object per member with keys `path`, `type`, `mode`, `target`, `exports`, and `sha256`. Use type `file` or `directory`; mode must be a four-digit octal string; target must be null; exports must be the manifest's list for files and an empty list for directories; sha256 must be the lowercase content SHA-256 for files and null for directories. `metadata_sha256` must be the lowercase SHA-256 of the UTF-8 JSON encoding of `entries`, with object keys sorted, no whitespace, and non-ASCII characters escaped.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
