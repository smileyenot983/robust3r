#!/usr/bin/env bash
# DRY_RUN=1 prints the resolved command; PYTHON selects the launcher interpreter.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CUT3R_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "$CUT3R_ROOT"
export PYTHONPATH="${CUT3R_ROOT}:${CUT3R_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"

BENCHMARK_CONFIG="${BENCHMARK_CONFIG:-${DATASET_CONFIG:-eval/benchmark/benchmark.yaml}}"
NUM_PROCESSES="${NUM_PROCESSES:-1}"
if [[ ! "$NUM_PROCESSES" =~ ^[1-9][0-9]*$ ]]; then
    echo "NUM_PROCESSES must be a positive integer" >&2
    exit 2
fi
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export CUDA_VISIBLE_DEVICES

args=(
    --config "$BENCHMARK_CONFIG"
)

if [[ -n "${CHECKPOINT+x}" ]]; then args+=(--checkpoint "$CHECKPOINT"); fi
if [[ -n "${MODEL_NAME+x}" ]]; then args+=(--model-name "$MODEL_NAME"); fi
if [[ -n "${MODEL_UPDATE_TYPE+x}" ]]; then args+=(--model-update-type "$MODEL_UPDATE_TYPE"); fi
if [[ -n "${AFG_TAU+x}" ]]; then args+=(--afg-tau "$AFG_TAU"); fi
if [[ -n "${AFG_POSE_TAU+x}" ]]; then args+=(--afg-pose-tau "$AFG_POSE_TAU"); fi
if [[ -n "${OUTPUT_ROOT+x}" ]]; then args+=(--output-root "$OUTPUT_ROOT"); fi
if [[ -n "${RUN_NAME+x}" ]]; then args+=(--run-name "$RUN_NAME"); fi
if [[ -n "${OUTPUT_DIR+x}" ]]; then args+=(--output-dir "$OUTPUT_DIR"); fi
if [[ -n "${DATASETS+x}" ]]; then args+=(--datasets "$DATASETS"); fi
if [[ -n "${SCENARIOS+x}" ]]; then args+=(--scenarios "$SCENARIOS"); fi
if [[ -n "${SIZE+x}" ]]; then args+=(--size "$SIZE"); fi
if [[ -n "${NUM_VIEWS+x}" ]]; then args+=(--num-views "$NUM_VIEWS"); fi
if [[ -n "${SEQ_LENGTH+x}" ]]; then args+=(--seq-length "$SEQ_LENGTH"); fi
if [[ -n "${REVISIT+x}" ]]; then args+=(--revisit "$REVISIT"); fi
if [[ -n "${SEED+x}" ]]; then args+=(--seed "$SEED"); fi
if [[ -n "${SEVEN_SCENES_ROOT:-}" ]]; then
    export PRIORSHIFT_7SCENES_ROOT="$SEVEN_SCENES_ROOT"
fi
if [[ -n "${NRGBD_ROOT:-}" ]]; then
    export PRIORSHIFT_NRGBD_ROOT="$NRGBD_ROOT"
fi
if [[ -n "${MANIFEST:-}" ]]; then
    args+=(--manifest "$MANIFEST")
fi
if [[ -n "${MAX_BATCHES:-}" ]]; then
    args+=(--max-batches "$MAX_BATCHES")
fi
if [[ -n "${MANIFEST_OUT:-}" ]]; then
    args+=(--manifest-out "$MANIFEST_OUT")
fi
if [[ -n "${SAVE_PLY_SCENARIOS+x}" ]]; then
    args+=(--save-ply-scenarios "$SAVE_PLY_SCENARIOS")
fi
if [[ -n "${SAVE_PLY_NUM_SAMPLES+x}" ]]; then
    args+=(--save-ply-num-samples "$SAVE_PLY_NUM_SAMPLES")
fi
if [[ -n "${AMP+x}" ]]; then
    case "${AMP,,}" in
        1|true|yes|on) args+=(--amp) ;;
        0|false|no|off) args+=(--no-amp) ;;
        *) echo "AMP must be a boolean value" >&2; exit 2 ;;
    esac
fi
if [[ -n "${FAST_INFERENCE+x}" ]]; then
    case "${FAST_INFERENCE,,}" in
        1|true|yes|on) args+=(--fast-inference) ;;
        0|false|no|off) args+=(--no-fast-inference) ;;
        *) echo "FAST_INFERENCE must be a boolean value" >&2; exit 2 ;;
    esac
fi
if [[ -n "${PRECISION+x}" ]]; then
    args+=(--precision "$PRECISION")
fi

launch_args=()
if [[ "$NUM_PROCESSES" -gt 1 ]]; then
    launch_args+=(--multi_gpu)
fi

echo "Robust3R config: ${BENCHMARK_CONFIG}"
launcher=(accelerate launch)
if [[ -n "${PYTHON:-}" ]]; then
    launcher=("$PYTHON" -m accelerate.commands.launch)
fi
command=(
    "${launcher[@]}" "${launch_args[@]}"
    --num_processes "$NUM_PROCESSES"
    --main_process_port "${MAIN_PROCESS_PORT:-29501}"
    eval/benchmark/launch.py "${args[@]}" "$@"
)
printf ' %q' "${command[@]}"
printf '\n'
if [[ "${DRY_RUN:-0}" == "1" ]]; then exit 0; fi
exec "${command[@]}"
