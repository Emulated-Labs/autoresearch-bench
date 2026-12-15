# Cross-language ABI identity

The project generates Rust exports and a C header from a profile-specific manifest, while its Go client still names development symbols. A solution builds each profile, inspects the dynamic symbol table and hashes the generated headers, then orders the producers according to their dependencies.
