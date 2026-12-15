Correct the stale installer metadata after the maintenance suite’s administration command rename, and produce the canonical inventory of the corrected linux/amd64 release with all documented commands installed from the archive. Build with the provided toolchain and regenerate from the canonical component definitions. Archive paths, checksums, and manifest entries must agree, with no old command.

The repository and offline installer are in `/app/suite`.

Write `/app/answer.json` as one JSON object with exactly `entries` and `metadata_sha256`. `entries` must be an array sorted by archive path. Each entry must have exactly `path`, `type`, `mode`, `target`, `exports`, and `sha256`. Include each installed executable: `path` is its archive path, `type` is `file`, `mode` is the four-digit octal string, `target` is null, `exports` is an array containing its installed basename, and `sha256` is the lowercase SHA-256 of its bytes. `metadata_sha256` is the lowercase SHA-256 of the generated manifest file’s exact bytes.

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB RAM, no GPU, no internet access.
