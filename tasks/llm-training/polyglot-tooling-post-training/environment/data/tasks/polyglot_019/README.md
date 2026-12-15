# Go runtime defaults across a workspace migration

The workspace exercises ServeMux compatibility and the TLS RSA key exchange default. The requested matrix compares the programs before and after changing their module and workspace versions, using per-main directives to retain the intended behavior. Running the probes in both workspace and module mode exposes the scope of those settings.
