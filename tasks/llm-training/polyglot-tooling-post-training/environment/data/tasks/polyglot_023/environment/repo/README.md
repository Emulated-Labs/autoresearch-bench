# Atlas workspace

The workspace contains a geometry SDK, its tools, and demonstration components.
Build everything with `cargo test --workspace`. The examples and benchmarks are
workspace members and use the same lockfile as the production crates.

The deployment targets are geo-sdk, geo-cli, geo-service, and geo-package.
The development targets are geo-examples and geo-bench. They are selected in a
separate Cargo invocation. Deployments request no root features; development
targets request no root features. For the deployment and development plans,
disable default features on every dependency edge, retaining each edge's explicit
feature list. No root package requests default features. Feature forwarding and
optional dependencies follow Cargo resolver 2 rules. Count only normal workspace
dependencies, including optional ones when activated; ignore build and dev edges.
