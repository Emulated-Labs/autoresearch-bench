# Published corpus boundary

The workspace contains a Rust parser whose build script traverses a corpus outside its package directory. The requested inventory distinguishes the package archive from the recursively visited inputs and the executable's output. A solution can inspect Cargo's package listing, trace the build script, hash the visited files, and run the executable.
