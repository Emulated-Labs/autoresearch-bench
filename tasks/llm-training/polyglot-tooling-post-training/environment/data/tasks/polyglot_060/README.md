# Device runtime dependency

The device package's development workspace can resolve a shared core package even when the device package fails to declare it. A standalone consumer needs that runtime dependency, and the core must stay external to the device bundle so consumers share its state.

The result describes two locked Node.js consumer graphs. Restore the device package's runtime declaration, then follow the lockfile's dependency edges for each set of roots. Registry records retain their lockfile source and integrity; workspace records use a digest of their repaired manifests. Development dependencies and optional peers that are not case roots do not enter those graphs.
