# Pulse release inventory

This task reconstructs a retry-aware report release from recorded Go test events. The existing collector intentionally collapses attempts; a correct reconstruction instead derives each view from distinct attempts and accounts for retransmitted events. The inventory describes exact bytes of the release, including its provenance and checksum manifest.
