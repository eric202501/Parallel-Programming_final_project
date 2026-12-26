#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./common.sh
# Offline analysis uses archived artifacts, without requiring the current build or a GPU.
python3 -B analysis/verification.py "$out"
python3 -B analysis/inspect_code.py "$out/compiler"
python3 -B analysis/benchmark.py "$out"
if [[ -e "$out/profiling/PASS" ]]; then
    python3 -B analysis/profiling.py "$out"
    python3 -B analysis/plots.py "$out"
else
    echo "Profiling not complete. Only numerical, static and benchmark summaries are available."
fi
sha256sum analyze.sh analysis/*.py > "$out/summary/scripts.sha256"
