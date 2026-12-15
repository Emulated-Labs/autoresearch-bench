Reconstruct the release inventory and corrected metadata from the finalized Debian package and its release manifest.

The release SBOM was generated from workspace modules before the binaries and package were finalized. Use `/app/release.deb`, `/app/release.sha256`, and `/app/manifest.json`; the source tree is at `/app/source` and the stale SBOM is `/app/workspace-sbom.json`.

Write `/app/answer.json` as one JSON object with `entries` and `metadata_sha256`. The entries must be ordered by path and contain `path`, `type`, `mode`, `target`, `exports`, and `sha256` as specified in `/app/FORMAT.md`.

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB memory, no GPU, no internet access.
