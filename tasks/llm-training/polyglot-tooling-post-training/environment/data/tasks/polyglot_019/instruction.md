Move the Go workspace to Go 1.22 while preserving gateway and worker legacy routing and TLS behavior, and adopting newer routing semantics for admin. Determine behavior before and after migration in both build modes.

Write `/app/answer.json` with the sole key `rows`. Order rows by mode (`workspace`, `off`) and scope (`gateway`, `admin`, `worker`). Each row must contain exactly `mode`, `scope`, `legacy`, `migrated`, `retained`, and `equivalent`. Behavior fields must be ordered probe outputs. `retained` must list required per-main Go debug settings as sorted `name=value` strings. `equivalent` must compare the behavior arrays.

For migrated builds, raise every module and `go.work` to Go 1.22 and retain the upgraded dependency. Use clean environments without a `GODEBUG` override. `off` means `GOWORK=off`; `workspace` uses the supplied workspace. Programs and probes are in `/app/relay`; Go and dependencies are available offline.

The time limit is 30 minutes. The machine has 4 CPU cores, 8 GB RAM, no GPU, and no internet access.
