# Independent release closure

The workspace has independent versions and exact internal dependency specifications. A release of a shared dependency requires its direct dependents to update their ranges and release; those releases can propagate further. The requested artifact records the complete fixed point, ownership, public graph, and a deterministic dependency-first build order. The reference computes the closure from workspace manifests and the change records.
