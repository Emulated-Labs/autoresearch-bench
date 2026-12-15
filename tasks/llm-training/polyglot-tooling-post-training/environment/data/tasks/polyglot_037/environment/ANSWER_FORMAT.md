# /app/answer.json

One JSON object with exactly these keys. Every array is sorted bytewise and has no duplicates.

```json
{
  "tags": ["..."],
  "workspace": {"modules": {"<module path>": "<version>"}, "packages": ["<import path>"]},
  "consumer":  {"modules": {"<module path>": "<version>"}, "packages": ["<import path>"]},
  "tag_only_packages": ["<import path>"],
  "replace_fault": {"file": "<path>", "line": 0, "module": "<module path>", "target": "<path>"},
  "vendor_mismatch": ["<module path>"],
  "vendor_digests": {"<module path>": "<64 hex digits>"}
}
```

## Definitions

**Target.** The program `example.com/evtflow/ingest/cmd/ingestd`.

**tags.** The build tags the production release build of `ingestd` uses, as the repository's own release procedure
defines them (not the development build, not other services' builds).

**Closure.** The packages `go list -deps` reports for the target when built with `tags`, excluding the standard
library, including the target itself. Its modules are the modules those packages come from.
`modules` maps each module path to the version the build selects. A module that is a member of the
workspace (a local directory) has the version `"local"`.

**workspace.** The closure when the target is built inside `/app/repo` with `go.work` active.

**consumer.** The closure when the target is built from a module outside the repository that has no `go.work`,
no `replace` directive, and a single requirement, `example.com/evtflow/ingest v0.8.0`, fetched from the module
proxy at `/app/proxy` (`GOPROXY=file:///app/proxy`).

**tag_only_packages.** Packages in the consumer closure that are not in the consumer closure of the same build
with no tags at all.

**Vendor tree.** `/app/repo/ingest/vendor`. The production image builds from it with `GOWORK=off` and
`-mod=vendor`. Intended content: what `go mod vendor` writes for the `ingest` module when every `replace`
in `ingest/go.mod` that points a module at a directory other than that module's directory in the workspace is
changed to point at the workspace directory, and nothing else is changed.

**replace_fault.** The `replace` directive in the repository that makes the shipped vendor tree differ from
the intended one: `file` (relative to `/app/repo`), `line` (1-based, the line holding the directive), `module`
(its left-hand module path), `target` (its right-hand path, as written).

**Module content digest.** For a module vendored at `vendor/<module path>/`: take every regular file under that
directory except files that belong to another vendored module (a module whose path is a longer prefix, vendored
below it), sort the files by their path relative to the module directory, and build the text consisting of one line
`<relative path>\t<sha256 of the file's bytes, lowercase hex>\n` per file. The digest is the lowercase hex
SHA-256 of that text. A module with no files has the SHA-256 of the empty text.

**vendor_digests.** The digest of every module listed in the intended `vendor/modules.txt`.

**vendor_mismatch.** The modules, among those of the intended vendor tree, whose digest in the shipped
vendor tree differs from the intended one.
