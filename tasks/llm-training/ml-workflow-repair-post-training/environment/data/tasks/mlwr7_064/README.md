# Training data lineage

The task reconstructs the object version used by each training run from lakeFS references and branch history. The reference solution walks all commits reachable from the repository's branches and tags, resolves each expression, and reads the object checksum from the API.
