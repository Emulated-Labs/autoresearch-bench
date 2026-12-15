# Offline schema closure

The roots reference locked JSON Schema snapshots, some of which reference other documents. Identify the transitive remote documents for each root by matching the lock against the available snapshots. The answer also commits to the complete lock. A solution can index snapshots by their byte hashes and traverse references from each root.
