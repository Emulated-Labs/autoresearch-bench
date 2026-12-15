# Macro archive investigation

The workspace contains a procedural macro whose expansion depends on a file outside its package. The requested record identifies the package listing, actual input, its digest, and the expansion observed by a consumer. A solution can inspect the macro and use Cargo and SHA-256 tooling to derive these values.
