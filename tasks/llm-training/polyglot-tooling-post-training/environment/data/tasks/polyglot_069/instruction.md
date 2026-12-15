Determine the platform-selected Go packages after repairing the Windows adapter’s missing hardware dependency. Use the repository at `/app/repo` and offline proxy at `/app/proxy`.

Use release versions from `deployment/releases.json`. Resolve fresh external consumers with Go 1.23, `-mod=mod`, `GOWORK=off`, and `CGO_ENABLED=0` for the Linux adapter, simulator, Windows adapter, and Windows adapter with `hardware`. Infer the missing requirement by selecting the highest hardware release that compiles the tagged adapter. Correct metadata only in a temporary proxy copy.

Write `/app/answer.json`, at most 100000 bytes, with a `cases` array. Each case must have `case` and `packages`; each package must contain `name`, `version`, `source`, and `integrity`. Sort cases by ID and packages by import path. Include every reached non-standard package, including the requested import. Use the full import path, containing module version, source `proxy`, and `sha256:` followed by the original proxy zip’s lowercase SHA-256.

Time limit: 30 minutes. Machine: 2 CPU cores, 4 GB RAM, no GPU, no internet access.
