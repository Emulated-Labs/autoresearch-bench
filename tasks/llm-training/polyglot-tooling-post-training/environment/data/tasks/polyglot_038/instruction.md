Determine a reproducible generation plan and its provenance from a clean state. The adapter workspace’s root generation runs modules in lexical order, although generators consume artifacts from other modules.

Write exactly one JSON object to `/app/answer.json` with keys `order`, `inputs`, and `outputs`. `order` is the lexicographically smallest topological order of module names. `inputs` maps each module name to an array of objects `{ "path": string, "sha256": string }`, containing the module’s own declared inputs and those of all its transitive prerequisites, deduplicated and sorted by path. Paths are relative to `/app/workspace`. Hash each file’s raw bytes using lowercase SHA-256 hex.

`outputs` is an array sorted by path, with one object `{ "path": string, "sha256": string }` per declared output. Its digest is SHA-256 of the UTF-8 concatenation, for each input record of the producing module in path order, of `path`, one ASCII space, its hex digest, and a newline. Do not include stale generated files as inputs. Module dependencies, input and output paths are declared in each `module.json`, relative to its module directory.

The workspace is at `/app/workspace`. Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB RAM, no GPU, no internet access.
