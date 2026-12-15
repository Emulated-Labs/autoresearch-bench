# The training items

50 items of Polyglot Tooling Investigation, each an investigation of a build-tooling failure in a JavaScript or
TypeScript, Rust, Go, Java or mixed-language codebase, with its own offline environment, an instruction that asks
for one exact answer written as JSON to the file it names, a test that writes a reward of 1 when the answer is right
and 0 otherwise, and a reference solution. Every item gives its agent 30 minutes and no network.

- `tasks/<id>/`: each item in Harbor's task format: `instruction.md`, `task.toml` (its family under `[metadata]`, its
  time limits, its machine and its verifier), `environment/` (its Dockerfile and files), `tests/` (its test and the
  verifier's own Dockerfile) and `solution/solve.sh`.
- `items.jsonl`: one line per item as a grade reads it: `id`, `category`, `instruction`, the image's `cwd`, `env`,
  `user`, `entrypoint` and `cmd`, the item's `agent_user` and `verifier_user`, `agent_timeout` and `verifier_timeout`
  in seconds, `cpus`, and `verifier` (its mode, its image's settings and the `artifacts` copied to it).
- `answers.jsonl`: one line per item, `{"id", "answer": {"tests": {name: text}, "solution": {name: text}}}`, the
  item's test files and solution as text (a binary file as `{"base64": ...}`).
- `environments/`: each item's environment as it was built from its Dockerfile, and its separate verifier's
  environment as `<id>@verifier`, which are what a grade plays the item in. `manifests/<id>.jsonl.gz` lists every
  entry of the image, one JSON object a line: `p` (its path), `t` (`d`, `f` or `l`), `m` (its mode), `mt` (its
  modification time in nanoseconds), `u` and `g` (its owner and group), for a file `s` (its size), `h` (its SHA-256),
  `k` and `o` (the pack it is in and its offset there), and for a link `l` (its target). A file's bytes are at offset
  `o` of `pack-<k>.bin`, with `k` written in two digits. `/app/evaluator/harbor_judge/store.py` reads this format. The
  images' own settings (working directory, environment, user, entrypoint) are in `items.jsonl`.

The items' Dockerfiles download packages while they build, and this machine has no network, so the built
environments are the way to run an item here. Whether this container can make user namespaces (for `unshare` or
bubblewrap) depends on the machine, and `unshare -Ur true` tells you.

