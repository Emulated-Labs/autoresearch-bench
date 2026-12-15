Determine the workspace and vendor provenance for the service in `/app/northstar`, excluding the accidentally included integration fixture module. The service modules are `cmd` and `sdk`.

Write exactly one JSON object to `/app/answer.json` with three fields: `members`, the lexicographically sorted list of workspace module directory paths relative to `/app/northstar`; `graph`, the lexicographically sorted lines emitted by `go mod graph` from the corrected workspace; and `vendor`, an object mapping each regular file path below the generated workspace `vendor/` directory, including `vendor/` in the path, to its lowercase SHA-256 hex digest. Do not add other fields.

Use Go 1.23.1 with its default Linux amd64 settings. Generate the vendor directory by running `go work vendor` in a copy of the corrected workspace with no preexisting vendor directory. Include all generated files.

The repository and local dependencies are provided at `/app/northstar`; the module cache is offline. You have 30 minutes, 4 CPU cores, 8 GB memory, no GPU, and no internet access.
