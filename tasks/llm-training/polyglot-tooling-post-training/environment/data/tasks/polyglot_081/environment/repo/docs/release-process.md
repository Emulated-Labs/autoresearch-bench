# Releasing

Tarballs are produced with `pnpm pack` from each package directory and uploaded by the release
job. Private packages (`tools/*`, `examples/*`) are never packed. Consumer smoke checks in
`consumers/` install a published tarball set and run the probe listed in each `probe.md`.
