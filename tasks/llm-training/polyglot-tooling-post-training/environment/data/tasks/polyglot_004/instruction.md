Reconstruct the dependency graphs for the releases in the local proxy after repairing the ambiguous import. For each case, use its corresponding directory as the main module with workspace mode off. Select the least versions that remove the duplicate codec provider while retaining the existing direct dependencies and preserving the codec APIs used by modules in that case. Require the codec child in every case. Resolve dependencies with Go's minimal version selection; do not use replace or exclude directives.

Fleetgate's codec moved from its parent Go module to a child module. The product and workspace are in `/app/fleetgate`; the offline module proxy is `/opt/proxy`.

Write `/app/answer.json` as one JSON object with a `cases` array. Include cases `gateway`, `cli`, `linux`, and `simulator`, sorted by case. Each case contains `case` and `packages`; packages are sorted by `name` and contain `name`, `version`, `source`, and `integrity`. List every selected dependency module, excluding the case's main module. The name is the module path, version is the selected Go module version, source is `proxy`, and integrity is the Go module zip's `h1:` sum.

Time limit: 30 minutes. Machine: 2 CPU cores, 2048 MB RAM, no GPU, no internet access.
