#!/bin/sh
set -eu
cd /app
sed -i '/python3 packaging\/assemble.py/i go run -mod=vendor ./cli/cmd/strata generate generated aws,azure' packaging/release.sh
sh packaging/release.sh
python3 packaging/inventory.py dist/strata-2.4.0.tar > /app/answer.json
