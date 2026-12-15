# Dashboard contract provenance

The dashboard's contract generator writes schemas and fixture documents. Consumers need the generated artifact before their own tasks and must invalidate it when generator inputs change. The answer records the task ordering and the inputs and generated output digests. The reference resolves the generator's runtime import graph, runs the generator with empty output directories, and hashes the resulting files.
