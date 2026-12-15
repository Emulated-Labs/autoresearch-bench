# Image provenance

Resolve run records against a local OCI image layout. Tags can move, indexes select by platform, and a config can be shared across distinct manifests. A correct solution traverses the descriptors, examines the complete blob store, and reports current reachability rather than inferring provenance from historical names.
