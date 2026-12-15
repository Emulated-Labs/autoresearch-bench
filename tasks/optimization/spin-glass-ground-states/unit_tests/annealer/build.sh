#!/usr/bin/env bash
set -euo pipefail
gcc -O3 -march=native -pthread -o solve solve.c -lm
