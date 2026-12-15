# RFC 0007: adopt pnpm

Status: Superseded by docs/MIGRATION.md

Proposal (draft, 2024-03): keep `link-workspace-packages=true` and `auto-install-peers=false` in
`.npmrc` so that bare version ranges keep linking, and use `workspace:*` for every internal
dependency. Overrides stay in the root `package.json` under `pnpm`.

Open question at the time: whether catalogs are worth it. (They were adopted; see MIGRATION.md.)
