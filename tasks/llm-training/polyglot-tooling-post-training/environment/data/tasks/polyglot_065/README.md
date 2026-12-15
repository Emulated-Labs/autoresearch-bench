# Mixed-edition release planning

This workspace centralizes Cargo package metadata and lints across diagnostic components. Its release policy retains an older no-std runtime. A release plan identifies each package's compatibility, the location of its metadata, and the ordering imposed by public dependencies. The runtime overrides its compatibility fields locally while retaining compatible inherited metadata.
