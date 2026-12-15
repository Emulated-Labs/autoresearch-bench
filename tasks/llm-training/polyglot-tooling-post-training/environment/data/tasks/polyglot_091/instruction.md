Determine the production and generator dependency closures for the release script in `/app/anchor-db`, along with the generated compatibility fixture, without adding the generator to production. The release script uses a generator omitted from the production vendor tree.

Write `/app/answer.json` as one JSON object with exactly these fields: `runtime_modules`, `tool_modules`, `producer`, and `fixture_sha256`. Each modules field must be a sorted array of unique `module/path@version` strings for non-standard-library modules that actually supply packages in the respective transitive import closure. Exclude the main project module. The runtime closure is for `go build ./...`; the tool closure is for the generator command named in the release script at the version in `release.lock`, including its own module. `producer` must contain the command's import path followed by its arguments, in order, as written in the script. `fixture_sha256` must be the lowercase SHA-256 of the generated output file's bytes.

Use the supplied Go installation, project, production vendor tree, and offline module proxy at `/opt/proxy`. The project is read-only, so work on a copy. No network is available.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
