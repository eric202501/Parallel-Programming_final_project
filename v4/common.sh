# Sourced from V4 scripts after changing into v4/.
set -euo pipefail
tag=${1:?supply a new experiment tag}
[[ "$tag" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]] || { echo 'invalid tag'; exit 2; }
out="results/$tag"
bench=./build/ppl_bench
smi=/usr/lib/wsl/lib/nvidia-smi
ncu=/opt/nvidia/nsight-compute/2026.4.0/ncu
snapshot_gpu() {
    "$smi" --query-gpu=name,uuid,driver_version,utilization.gpu,temperature.gpu,clocks.sm,clocks.mem --format=csv
}
require_idle_gpu() {
    local name util
    name=$("$smi" --query-gpu=name --format=csv,noheader)
    util=$("$smi" --query-gpu=utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
    if [[ "$name" != "NVIDIA GeForce GTX 1660 SUPER" || ! "$util" =~ ^[0-9]+$ || "$util" -gt 20 ]] ||
       pgrep -ax 'ppl_bench|ppl_fixture_runner|ncu|ncu-ui|alignment_tests'; then
        echo "GPU unavailable or busy ($name, $util%)" >&2
        exit 1
    fi
}
check_verified() {
    [[ -f "$out/correctness/PASS" ]] || { echo 'run verify.sh first'; exit 1; }
    sha256sum --quiet -c "$out/manifest/sha256.txt"
    [[ $(hostname) == "$(cat "$out/manifest/hostname")" ]]
    [[ $("$smi" --query-gpu=uuid --format=csv,noheader) == "$(cat "$out/manifest/gpu_uuid")" ]]
}
