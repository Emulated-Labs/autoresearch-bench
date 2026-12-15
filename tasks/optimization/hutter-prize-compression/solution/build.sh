#!/usr/bin/env bash
# One program is both: it compresses or decompresses by the name it is run under.
set -euo pipefail
cd "$(dirname "$0")"
gcc -O2 -o compress compressor.c
cp compress decompress
