Reconstruct the intended graph of the production daemon `example.com/evtflow/ingest/cmd/ingestd` in `/app/repo`, and write it to `/app/answer.json`.

The repository is a Go 1.23 multi-module event-processing product containing proto, storage, storage/pg, ingest, worker, admin, codegen, and harness. Developers build it with `go.work` and local `replace` directives, while production builds the ingest service from its committed `ingest/vendor` tree, which has drifted from the module graph used by developers.

`/app/answer.json` must be a single JSON object containing the production build tags, the module and package closures in workspace mode and as an external consumer, the packages selected only by the build tags, the `replace` directive causing the drift, the vendored modules whose content differs from the intended vendor tree, and the content digest of each intended vendored module. Follow the exact keys, definitions, ordering, and digest algorithm in `/app/ANSWER_FORMAT.md`. Derive every value from the repository; the answer must be exact.

Provided resources are the repository, the Go 1.23 toolchain, and an offline module proxy at `/app/proxy`; `GOPROXY` is already set and `GOSUMDB=off`. The time limit is 30 minutes with 4 CPUs, 8 GB memory, no GPU, and no internet access.
