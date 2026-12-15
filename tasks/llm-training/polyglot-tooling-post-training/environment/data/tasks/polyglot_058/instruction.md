Determine the canonical inventory of the repaired release. The Shipyard release staging step loses CLI executability and retains a machine-specific interpreter. The repository is at `/app/repo`.

The repaired staging output is identical to `npm run release`, except every file named by a package's `bin` mapping has mode 0755 and its first line is replaced by `#!/usr/bin/env node` followed by LF. Other files retain their bytes and mode 0644. Do not modify package manifests.

Write exactly one JSON object to `/app/answer.json` with keys `packages` and `entries`. `packages` is an object mapping each package name to the SHA-256 of its package.json parsed and serialized as UTF-8 JSON with sorted keys, no whitespace, and non-ASCII characters unescaped. `entries` is an array sorted by `path`; include every staged regular file. Each entry has exactly `path`, `type`, `mode`, `target`, `exports`, and `sha256`. Paths are `<package directory>/<staged relative path>`. Type is `file`, target and exports are null, and mode is a four-digit octal string. Hash the file bytes in lowercase hexadecimal.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
