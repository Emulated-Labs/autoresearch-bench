# Release inventory

The staged Debian package contains a Graphite server, a storage utility, and their installation files. Its early workspace SBOM predates the final build. Reconstructing the inventory requires reading package members and each executable's embedded Go build information, then normalizing the release metadata.
