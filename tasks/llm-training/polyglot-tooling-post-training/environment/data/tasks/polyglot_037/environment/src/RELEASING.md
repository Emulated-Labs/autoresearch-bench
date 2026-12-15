# Releasing

Services are built from their own module directory with `make release`.
`ingest/vendor` is committed and is what the production image builds from
(`GOWORK=off`, `-mod=vendor`). Day-to-day work uses `go.work`.
