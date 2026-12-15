#!/bin/sh
# Container ENTRYPOINT: make sure the root-owned scoring daemon is up, then hand off to whatever
# command the runtime asked for.
#
# Single container only (the task format does not support compose / multi-service), so the daemon
# runs as a background process rather than as its own service.
#
# This is a best-effort hook, not the guarantee. The image's USER is `agent`, so this script runs as
# the agent uid and cannot start a root daemon by itself: it goes through the setuid
# `seqdesign-ensure`, which is also what the task.toml healthcheck calls. The healthcheck is the
# guarantee: harbor's modal environment overrides ENTRYPOINT with its own keepalive command, so on
# that venue this file is never executed.
#
# Never fatal: if the daemon cannot start, the container still comes up, and the first oracle call
# tries again and says why if it cannot.
set -u

/usr/local/bin/seqdesign-ensure || echo "[entrypoint] scoring daemon not up; see /opt/seqdesign/daemon.log" >&2

[ "$#" -eq 0 ] && exec sh -c "sleep infinity"
exec "$@"
