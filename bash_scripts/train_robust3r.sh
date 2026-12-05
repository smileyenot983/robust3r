#!/usr/bin/env bash
# Usage: bash bash_scripts/train_robust3r.sh [Hydra options and overrides]
# Set TRAIN_CONFIG, NUM_PROCESSES, CUDA_VISIBLE_DEVICES, or PYTHON as needed.
# DRY_RUN=1 prints the command without starting Python or allocating a GPU.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUT3R_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "$CUT3R_ROOT"
export PYTHONPATH="${CUT3R_ROOT}:${CUT3R_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

NUM_PROCESSES="${NUM_PROCESSES:-1}"
if [[ ! "$NUM_PROCESSES" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_PROCESSES must be a positive integer" >&2
    exit 2
fi

launcher=(accelerate launch)
if [[ -n "${PYTHON:-}" ]]; then
    launcher=("$PYTHON" -m accelerate.commands.launch)
fi
launch_args=()
if [[ "$NUM_PROCESSES" -gt 1 ]]; then
    launch_args+=(--multi_gpu)
fi
command=(
    "${launcher[@]}" "${launch_args[@]}"
    --num_processes "$NUM_PROCESSES"
    --main_process_port "${MAIN_PROCESS_PORT:-29501}"
    src/train.py
    --config-name "${TRAIN_CONFIG:-blind3r_depthenc_512_v64}"
    "$@"
)

printf ' %q' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
exec "${command[@]}"
