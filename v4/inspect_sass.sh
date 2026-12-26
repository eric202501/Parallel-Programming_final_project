#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
sha256sum --quiet -c "$out/manifest/sha256.txt"
cuobjdump --dump-sass "$bench" > "$out/compiler/code.sass"
cuobjdump --dump-resource-usage "$bench" > "$out/compiler/resources.txt"
python3 -B analysis/inspect_code.py "$out/compiler"
