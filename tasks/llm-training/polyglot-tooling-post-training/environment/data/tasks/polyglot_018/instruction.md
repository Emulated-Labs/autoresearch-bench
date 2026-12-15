Migrate the test suite in `/app/repo` from Jest to Vitest and determine whether each existing test retains its outcome under Vitest with the same test environment. Preserve package boundaries, the browser environment, and snapshots when translating the suite; do not change product code.

The repository and dependencies are provided at `/app/repo`. Run the legacy suite with `NODE_OPTIONS=--experimental-vm-modules npm run test:legacy`.

Write `/app/answer.json` as a JSON array ordered lexicographically by `scope` and then `case`. Include every test case exactly once. Each object must contain exactly these string fields: `scope` (package directory name), `case` (test title), `legacy` and `migrated` (each `passed` or `failed`), `environment` (`node` or `jsdom`), and `verdict` (`compatible` when both outcomes are `passed`, otherwise `incompatible`).

Time limit: 30 minutes. Machine: 2 CPU cores, 4096 MB memory, no GPU, no internet access.
