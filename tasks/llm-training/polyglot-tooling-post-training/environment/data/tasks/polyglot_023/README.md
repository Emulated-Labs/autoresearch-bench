# Workspace feature planning

This task asks for a complete, canonical Cargo workspace dependency and feature plan. Resolver 2 separates several feature contexts but does not separate ordinary dependencies of packages selected together. The production and development selections therefore run separately, and dependency defaults are disabled while explicit edge features remain. A solution must resolve optional dependencies and transitive feature forwarding, then classify reachability and order the dependency graph.
