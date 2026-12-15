# Checkpoint subtree transplant

This task combines parameters from two committed snapshots of related Flax models into a new Orbax checkpoint. The plan includes nested overrides, a renamed embedding, an added layer, a shape mismatch and removed subtrees. A solution must resolve paths and shapes before saving the resulting pytree.
