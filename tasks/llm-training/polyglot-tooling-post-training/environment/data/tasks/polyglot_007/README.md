# Relay release plan

A workspace with independently versioned packages has accumulated inconsistent release ranges. The task is to identify the complete published dependency plan and its prerequisite order from package manifests and the release policy. A solution inventories packages and owners, replaces each internal published range with the policy's compatible range, and performs a stable topological sort.
