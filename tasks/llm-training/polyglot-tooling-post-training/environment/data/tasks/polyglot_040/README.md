# Offline toolchain repair

A nested module requests a newer patch toolchain than the installed, approved release. Inspect the policy and manifests, correct the mismatch, run the module checks offline, and lock the transitive local module graph. The lock hashes the repaired manifests and records each module once per target.
