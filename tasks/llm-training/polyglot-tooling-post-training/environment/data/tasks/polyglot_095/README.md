# Workspace fixture boundary

A Go service workspace accidentally treats a test fixture as a main module. The answer records the intended workspace membership, its module graph, and hashes of the generated workspace vendor tree. The fixture supplies the same module path as a local dependency, making the distinction observable in the selected source.
