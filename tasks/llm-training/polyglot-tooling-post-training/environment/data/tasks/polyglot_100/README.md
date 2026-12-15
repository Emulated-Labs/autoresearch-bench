# Channel registry provenance

This task asks for a reproducible command registry and the descriptor inputs responsible for each command. The checked-in generator traverses directories in filesystem order and the checked-in output is stale. Disabled descriptors are decoys. A solution must resolve dependencies, select a canonical topological order and compute each command's transitive input set and digest from the snapshot. The reference script derives the result directly from the descriptors.
