# Maintenance suite

The agent reports the configured database. `dbctl inspect FILE` inspects a snapshot; `db-backup FILE` writes one and `db-restore FILE` reads it. Set DB_NAME to select the database.

Run `release/build.sh` from any directory. It creates an uncompressed release archive, its checksum, and an installer manifest in dist. `python3 installer/install.py dist/maint-suite.tar dist/manifest.json PREFIX` installs the manifest's components. The release component definitions in release/components.json are the input to manifest generation.
