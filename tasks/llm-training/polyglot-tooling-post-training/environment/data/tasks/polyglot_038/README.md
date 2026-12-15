# Adapter generation provenance

The workspace contains independently generated Go modules and a TypeScript client. Their manifests describe generation dependencies that are not Go imports. Derive a clean, deterministic generation order and a transitive provenance inventory; existing generated files are deliberately stale. A solution reads the manifests and input bytes, computes a topological ordering and hashes the transitive input sets.
