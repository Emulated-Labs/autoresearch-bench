#!/bin/sh
# Bring up the root-owned scoring daemon, idempotently. Root-owned 0700: the only way any other uid
# reaches this is /usr/local/bin/seqdesign-ensure, which is setuid root and execs exactly this file
# with a two-variable environment.
#
# Every path and every tunable is hardcoded. This script runs as root on behalf of the agent uid, so
# it must not read one byte of the caller's environment: PYTHONPATH would let the agent shadow
# `torch` from the workspace and run code as root (and read the weights that way), and
# SEQDESIGN_SESSION_BUDGET, which the daemon reads, would let it raise its own session meter.
set -u

SOCKET=/run/seqdesign/oracle.sock
STATE=/opt/seqdesign
PYTHON=/opt/venv/bin/python
LOG="$STATE/daemon.log"

# Never run anything from the caller's working directory.
cd /

[ -x "$PYTHON" ] || { echo "[seqdesign] no interpreter at $PYTHON" >&2; exit 1; }

mkdir -p /run/seqdesign 2>/dev/null || true
chmod 755 /run/seqdesign 2>/dev/null || true

# One start at a time: two callers that both find the daemon down would each start one, each with
# its own meter. The lock is released when this script exits; the daemon never holds it.
exec 9>/run/seqdesign/.start.lock
flock 9

# Up means something accepts a connection: after a container restart (arx pauses and resumes runs)
# the socket file outlives the daemon. -I keeps the probe off the caller's paths and environment.
[ -S "$SOCKET" ] && "$PYTHON" -I -c 'import socket, sys; socket.socket(socket.AF_UNIX).connect(sys.argv[1])' "$SOCKET" 2>/dev/null && exit 0

# Whatever is left at that path is dead: a leftover regular file (not a socket) would make bind()
# fail forever, and a stale socket (nothing answered the probe above) would end the wait below
# before the new daemon binds.
rm -f "$SOCKET"

env -i PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin \
    HOME=/root TMPDIR=/tmp TORCH_HOME="$STATE" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    SEQDESIGN_SOCKET="$SOCKET" SEQDESIGN_STATE_DIR="$STATE" \
    setsid "$PYTHON" "$STATE/oracled.py" </dev/null >>"$LOG" 2>&1 9>&- &

i=0
while [ ! -S "$SOCKET" ] && [ "$i" -lt 240 ]; do
    sleep 0.5
    i=$((i + 1))
done

if [ -S "$SOCKET" ]; then
    echo "[seqdesign] scoring daemon up on $SOCKET"
    exit 0
fi
echo "[seqdesign] scoring daemon failed to bind $SOCKET; last lines of $LOG:" >&2
tail -n 20 "$LOG" >&2 2>/dev/null || true
exit 1
