# Catalog split in an event-stream workspace

The workspace uses named pnpm catalogs for its stable protocol and a separately maintained migration fixture. The HTTP adapter escaped the stable catalog during migration. Repair its dependency and peer range, regenerate the lockfile offline, and traverse the production dependency closures to identify the resulting external packages. The migration closure must remain on its own protocol version.
