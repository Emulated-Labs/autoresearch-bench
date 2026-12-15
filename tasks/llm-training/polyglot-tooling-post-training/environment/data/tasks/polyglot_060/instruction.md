Determine the corrected Node.js runtime graphs while preserving one shared core runtime. The device package’s runtime dependency is available in the workspace development environment but absent from its published contract. Before resolving, repair the package’s missing runtime declaration at its existing workspace version and leave unrelated declarations intact. Follow `/app/FORMAT.md` for resolution and normalization.

The workspace is at `/app/repo`, and consumer manifests are in `/app/consumers`. Root development dependencies are not consumer roots.

Write `/app/answer.json` as one JSON object with a `cases` array. Each case must have `case` and `packages`; each package must have `name`, `version`, `source`, and `integrity`. Include exactly two cases, sorted by case: `device`, rooted at `packages/device`, and `device-react`, rooted at `packages/device`, `react`, and `react-dom`. Use the versions in the supplied lockfile.

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB memory, no GPU, no internet access.
