# Training output reconciliation

The current sweep and earlier sweeps share a Luigi output directory. Reconcile the directory against the current Cartesian grid by constructing the same tasks, preserving the YAML value types, and comparing their task IDs to the filenames. The report separates matching outputs, old or otherwise unmatched outputs, and current tasks whose outputs are absent.
