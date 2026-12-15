# Drifted vendor tree in a multi-module Go service

Item of the `dependency-lockfile` family. The repository (`/app/repo`) is a synthetic event-processing product with
eight modules. Local development resolves everything through `go.work`; an external consumer resolves published
module versions from an offline file proxy; production builds `ingest` from a committed vendor tree.

## What the solver has to do

Write `/app/answer.json` as defined in `environment/ANSWER_FORMAT.md`: production tags, workspace and consumer
closures, tag-only packages, the faulty `replace`, the modules whose vendored content differs from the intended
vendor tree, and the intended per-module content digests.

## Why it is subtle

- The faulty directive (ingest pins a frozen pre-split copy of the `storage/pg` adapter) is invisible in workspace
  mode (a `go.work` replace overrides it) and in consumer mode (a dependency's `replace` is ignored); it only
  acts in the vendor build. Another module carries the same directive without affecting ingest.
- Workspace and consumer modes select different versions (x/sync v0.9.0 from a workspace sibling vs v0.8.0) and
  different packages (HEAD vs published ingest v0.8.0).
- Packages and a whole module (`storage/wal`, `xxhash`) are reachable only with the `walsync` tag; the vendor
  tree lacks them, and other vendored modules were altered (documentation stripped) without any build error.
- The digests require reproducing what `go mod vendor` writes with the directive fixed.

## Solution

`solution/solve.sh` computes every field with `go list`, a scratch consumer module, and `go mod vendor` on a
scratch copy with the directive corrected.

## Grading

The reward is 1 only if the answer file is a regular JSON file equal to the expected object in every field.
