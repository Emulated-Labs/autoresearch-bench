# Independent release policy

The workspace consists of the directories named in the root package.json `workspaces` array. Package names, versions, and runtime dependencies are in their package.json files. A public edge is a `dependencies` entry whose name is another workspace package. Dev dependencies are not public edges.

Each entry in changes.json requests a bump of the named package. Apply the strongest requested bump (major > minor > patch). A major bump increments major and resets minor and patch; a minor bump increments minor and resets patch; a patch bump increments patch. A package with no bump retains its version. For every public edge, if the dependency's planned version differs from the exact version in the original edge, the dependent must release at least a patch and the edge must use the dependency's planned exact version. Repeat until stable. No other package changes version. All original internal versions are exact versions.

The JSON fields are arrays:

* `packages`: objects with `name`, `version`, `bump` (one of `major`, `minor`, `patch`, `none`), ordered by name.
* `ownership`: objects with `name`, `path`, ordered by name; path is the workspace directory relative to `/app/sdk`.
* `public_edges`: objects with `from`, `to`, `range`, ordered lexically by `(from, to)`; range is the planned exact version.
* `build_order`: all package names. Starting with no packages built, repeatedly select the lexically smallest unbuilt package whose public dependencies have all been built.

Ordering uses Unicode code point order. JSON contains no extra keys or entries.
