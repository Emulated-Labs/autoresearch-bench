In `/app/project`, repair the model build to use the pinned vendored compiler already in the offline dependency store, then inventory the dependency closures of the server and simulator.

The device workspace currently relies on a host `protoc` that is absent in this environment. Use the existing lockfile and offline store.

Write `/app/answer.json` as a JSON object with exactly `targets` and `lock_digest`. `targets` is an array ordered by target name, with entries containing `name` and `closure`. The target names are `device-server` and `device-simulator`. Each closure is the complete transitive Cargo package graph for that package, including itself and build dependencies, without filtering platform-specific edges. Include each package once per closure. Each record has exactly `name`, `version`, `source`, and `integrity`; sort records by those four strings. For workspace packages, use `source` = `workspace` and `integrity` = `-`; for registry packages, use the Cargo.lock source and checksum.

Compute `lock_digest` as lowercase SHA-256 of the UTF-8 concatenation of each distinct record in the union, sorted by the same fields and formatted as `name<TAB>version<TAB>source<TAB>integrity<LF>`.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
