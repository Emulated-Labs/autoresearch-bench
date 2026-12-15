# Workspace Cartography

The repository contains a nested Cargo tool whose intended workspace boundary was lost. The answer records local package ownership, re-exported dependencies, and a deterministic dependency-first ordering. Recovering it requires inspecting both manifests and source; private dependencies affect the ordering without becoming public edges.
