# Checkpoint name alignment

Determine the shape-compatible longest-suffix assignments made by detectron2's checkpoint alignment on a set of constructed model manifests. The checkpoint shape manifest combines shapes extracted from torchvision's ResNet-18 weights with detector-shaped entries. Variants include changed shapes, additional prefixes, and a duplicate use of a checkpoint key. The actual implementation raises on a duplicate only after shape compatibility is checked. The solution derives the assignments from the provided manifests and implementation semantics.
