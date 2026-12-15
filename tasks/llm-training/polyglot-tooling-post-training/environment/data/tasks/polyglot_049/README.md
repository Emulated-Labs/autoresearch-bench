# Explicit SDK profiles

This task asks for a semantic migration inventory for a multi-crate Rust client suite. The retired generator and the v2 converter expose different defaults; the inventory records both observed surfaces and the explicit profiles needed to preserve the old ones. A solution can inspect the generator and schemas, run both paths, and derive profiles target by target.
