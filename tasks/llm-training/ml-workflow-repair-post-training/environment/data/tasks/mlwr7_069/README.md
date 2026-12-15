# Validation history gate

Reconstruct each training run's decision from the archived Great Expectations checkpoint results. Results from the old suite, warning-only failures, later revalidations and offsets require careful treatment. The output records the first batch that prevented a run from proceeding.

A solution reads the result archive and run records, joins each consumed batch to its most recent eligible validation, and writes the decisions in run order.
