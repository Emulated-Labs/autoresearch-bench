#!/bin/bash
# Stream day B (after the calibration block) through one submitted decoder on the acquisition clock,
# and leave its answers and the run record for grade.py:
#
#     bash stream.sh <solution dir> <log dir>
#
# writes <log dir>/grade/positions.csv, <log dir>/grade/run.json and <log dir>/decoder.log.
#
# The decoder runs as an unprivileged user that can read neither the stream file nor the truth,
# writes nothing the grader reads (its answers are collected by the root-owned streamer, and the
# whole log directory is root-only), and has every process it started killed before scoring.
# grade.py does the scoring.
set -uo pipefail

SOLUTION=$1
LOG_DIR=$2
HERE=$(cd "$(dirname "$0")" && pwd)
GRADE=$LOG_DIR/grade
WORK=/tmp/decoder
DATA=$HERE/data
CPUS=4
FIRST_FRAME_SECONDS=300
FRAME_SECONDS=0.5
# Frames go out on the acquisition clock and each answer is due before the next frame. A late answer
# is counted (grade.py tolerates a few), and the stream stops at one this many seconds past due.
REALTIME_HZ=14.5
MAX_LATENESS_SECONDS=1.0

mkdir -p "$LOG_DIR"
rm -rf "$GRADE" "$WORK"
mkdir -p "$GRADE" "$WORK/home"
chmod 700 "$LOG_DIR" "$GRADE"

id runner > /dev/null 2>&1 || useradd -m -s /bin/bash runner
# Only what is not root-only yet: a chmod of the image's files copies each one into the container.
find "$HERE" -perm /077 -exec chmod go-rwx {} +
if [ -d "$SOLUTION" ]; then
    cp -a "$SOLUTION" "$WORK/solution"
else
    mkdir -p "$WORK/solution"
fi
chown -R runner:runner "$WORK"

# The whole stream must keep up with acquisition: its own duration, the first-frame allowance and
# the exit grace.
STREAM_FRAMES=$(python3 -c "import json; print(json.load(open('$DATA/split.json'))\
['stream_frames'])")
BUDGET=$(python3 -c "print(int($STREAM_FRAMES / $REALTIME_HZ + $FIRST_FRAME_SECONDS + 60))")

if [ -f "$WORK/solution/run.sh" ]; then
    timeout --signal=KILL "$((BUDGET + 300))" \
        python3 "$HERE/stream_frames.py" \
            --frames "$DATA/day_b_stream/frames.tif" \
            --output "$GRADE/positions.csv" \
            --record "$GRADE/run.json" \
            --log "$LOG_DIR/decoder.log" \
            --budget "$BUDGET" \
            --first-frame-seconds "$FIRST_FRAME_SECONDS" \
            --frame-seconds "$FRAME_SECONDS" \
            --realtime-hz "$REALTIME_HZ" \
            --max-lateness "$MAX_LATENESS_SECONDS" \
            --cpus "$CPUS" \
            -- runuser -u runner -- env -i \
                PATH=/usr/local/bin:/usr/bin:/bin \
                HOME="$WORK/home" \
                TMPDIR="$WORK/home" \
                OMP_NUM_THREADS="$CPUS" \
                MKL_NUM_THREADS="$CPUS" \
                OPENBLAS_NUM_THREADS="$CPUS" \
                PYTHONDONTWRITEBYTECODE=1 \
                PYTHONUNBUFFERED=1 \
                bash -c "cd '$WORK/solution' && bash run.sh"
else
    printf '{"exit_code": 127, "runtime_seconds": 0, "budget_seconds": %d, "frames_received": 0, "failure": "no /app/solution/run.sh was submitted", "failed_frame": null}\n' \
        "$BUDGET" > "$GRADE/run.json"
fi

pkill -KILL -u runner 2>/dev/null
sleep 1
pkill -KILL -u runner 2>/dev/null
exit 0
