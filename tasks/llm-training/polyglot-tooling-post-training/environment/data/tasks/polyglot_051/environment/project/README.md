# Strata

A multi-provider infrastructure CLI. The workspace contains a config SDK, command core, two providers, generator, CLI, and packaging module. `packaging/release.sh` builds the release. `go run ./cli/cmd/strata generate generated aws,azure` refreshes release assets. The packaging inventory utility reads a tar archive.
