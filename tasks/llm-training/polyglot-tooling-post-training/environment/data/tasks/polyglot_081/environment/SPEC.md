# Answer format

`/app/answer.json` is one JSON object with exactly the six keys below. It describes the repository
in `/app/repo` after the cutover of `docs/MIGRATION.md` has been applied, pnpm 10.18.3 has
generated the lockfile from the offline store, and each public package has been packed with
`pnpm pack`. Object key order and whitespace do not matter; list order is as stated.

## `importers`
Object keyed by importer path exactly as in `pnpm-lock.yaml` (`"."`, `"packages/core"`, ...), one
entry per workspace project. Each value maps the sections `dependencies`, `devDependencies`,
`optionalDependencies` (a section with no entries is omitted) to objects `name -> {"specifier",
"version"}`, exactly as pnpm records them in the lockfile's `importers`: `specifier` is the
manifest specifier after cutover, `version` is the resolved version including any peer-context
and `patch_hash` suffix, or `link:<relative path>` for workspace packages. Entries pnpm adds
to an importer on its own are included.

## `peer_contexts`
For every package `name@version` that has at least one key in the lockfile's `snapshots` with a
parenthesised suffix: `"name@version" -> sorted list of all its snapshot keys`, spelled as in the
lockfile.

## `optional_by_platform`
For each importer whose registry dependencies (its own non-`link:` entries, followed through
snapshot `dependencies` and `optionalDependencies`, ignoring peer suffixes) reach a lockfile
package that declares `os` or `cpu`: an object for the platforms `linux-x64`, `darwin-arm64`,
`win32-x64` (os-cpu), each a sorted list of `name@version` of the reached packages that install on
that platform. A package installs when its `os` list and its `cpu` list each either are absent,
contain the platform's value, or (for entries written `!x`) do not exclude it. Importers that reach
no such package are omitted; a platform with no matches has an empty list.

## `build_layers`
List of lists of importer paths (the root `"."` excluded). Project `P` has these prerequisites:
every other workspace project it links to (`link:` entries of any section in its importer), and
the owner of each `src/gen` directory in `P` (see rule 5 of the cutover) when that is not `P`
itself. A project with no prerequisites is in layer 0; otherwise its layer is one more than the
highest layer among its prerequisites. Each layer lists its paths sorted; layers are in order.

## `tarballs`
For every non-private workspace package, keyed by package name, the following keys of the
`package.json` inside its packed tarball, when present: `version`, `main`, `module`, `types`,
`exports`, `bin`, `dependencies`, `devDependencies`, `optionalDependencies`, `peerDependencies`,
`peerDependenciesMeta`, with values exactly as packed.

## `consumers`
One entry per directory of `consumers/`, keyed by directory name, `{"ok": bool, "problems": [...]}`
with `problems` sorted and `ok` true only when it is empty. Only `dependencies` of the consumer's
`package.json` count; its `@tracelit/*` entries are exact versions. The manifest of a consumer's
`@tracelit/<n>@<v>` is the packed `package.json` when `<v>` is the current workspace version, else
the `package.json` of `releases/tracelit-<n>-<v>.tgz`; a missing tarball gives the problem
`unavailable:@tracelit/<n>@<v>`. Starting from the consumer's `@tracelit/*` entries and following
each manifest's `@tracelit/*` `dependencies` and `optionalDependencies` (taken at the current
workspace version, which must satisfy the range, else the problem
`unsatisfied:<pkg>@<v>:<dep>@<range>`), every visited manifest's `peerDependencies` must be met by
the consumer's own `dependencies`. For each peer `P` with range `R`: absent and not marked optional
in `peerDependenciesMeta` gives `peer-missing:<pkg>@<v>:P`; present with an exact version that does
not satisfy `R` (semver) gives `peer-mismatch:<pkg>@<v>:P@<version>`.
