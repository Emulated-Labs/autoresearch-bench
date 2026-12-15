# Release policy

All packages in packages/ are public and independently versioned. Their current versions are the release versions. The x-owner field identifies the accountable team. The external consumers require compatible upgrades within the current major for each internal production or peer dependency; express that window as a caret followed by the target package version. Development-only dependencies do not form published edges. Dependencies and peer dependencies are distinct edges. Build prerequisites are all internal production and peer dependencies.
