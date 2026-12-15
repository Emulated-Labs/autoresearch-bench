# Worker package artifact

The package's development imports bypass npm's published file list and conditional exports. The desired artifact includes generated worker assets and distinguishes the browser entry from the Node entry. The answer describes the corrected tarball, build order, and source provenance. One way to derive it is to repair a disposable copy, build it, inspect the packed archive and hash the source and generated assets.
