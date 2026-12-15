#!/usr/bin/env bash
# The reference design (README.md, "Known scores"): a density-based adjoint design of this
# triplexer, made legal for the minimum feature rule. This puts its layout in /app/design and
# submits it.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

cp "$here/layout.csv" /app/design/layout.csv

submit --name reference --notes "the reference design: a density-based adjoint design, made legal for the feature rule"
submit --list
