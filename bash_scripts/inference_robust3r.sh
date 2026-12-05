#!/usr/bin/env bash
# Usage: bash bash_scripts/inference_robust3r.sh --images-dir ... --output-dir ...
# Add --depths-dir, --poses-dir, and/or --intrinsics independently.
# DRY_RUN=1 prints the command without starting Python or allocating a GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUT3R_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$CUT3R_ROOT"
export PYTHONPATH="${CUT3R_ROOT}:${CUT3R_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

command=(
    "${PYTHON:-python3}" demo.py
    --config "${BENCHMARK_CONFIG:-eval/benchmark/benchmark.yaml}"
    "$@"
)

printf ' %q' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
exec "${command[@]}"
