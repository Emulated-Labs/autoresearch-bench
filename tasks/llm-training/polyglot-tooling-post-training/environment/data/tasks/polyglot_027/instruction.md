Inventory the identities and source provenance of the Quayside client’s GraphQL Code Generator persisted-document CLI operations, including fragments moved into feature packages.

Write `/app/answer.json` as a JSON object with exactly one key, `operations`, containing an array sorted by operation name. Each entry must have exactly `operation` (the name), `inputs` (an array), and `hash` (the lowercase SHA-256 persisted-document identity). Each input must have exactly `path` and `sha256`. The path must be relative to `/app/repo`, and the digest must cover the file’s exact bytes. Sort inputs by path. Include the operation’s file and each file defining a transitively spread fragment exactly once; exclude unrelated files. Generate the hash using the client preset with the provided configuration and current sources. Include every operation under `packages/sdk/operations`.

The repository and installed dependencies are at `/app/repo`; `codegen.yml` specifies the source locations and generator settings.

Time limit: 30 minutes. Machine: 4 CPU cores, 8 GB memory, no GPU, no internet access.
