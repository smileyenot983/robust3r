#!/usr/bin/env bash
# Use the existing environment; datasets are mounted read-only.
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/../.." && pwd)"
docker_flags=()
if [[ "${1:-}" == "run" ]]; then
  docker_flags+=(--gpus "device=${OUTAGE_GPU:-0}" --ipc=host)
fi
docker run --rm "${docker_flags[@]}" \
  --user "$(id -u):$(id -g)" \
  -e MPLCONFIGDIR=/tmp/mpl -e OPENCV_IO_ENABLE_OPENEXR=1 \
  -e "RGBD_ROOT=${RGBD_ROOT:-/workspace/data1/eval_cuter}" \
  -e "SCANNET_ROOT=${SCANNET_ROOT:-/workspace/data1/scans_test_prepared}" \
  -v "$repo_dir:/workspace/cut3r" \
  -v "${RGBD_HOST_ROOT:-/mnt/data/r.khafizov}:/workspace/data1:ro" \
  -w /workspace/cut3r \
  --entrypoint /miniconda/envs/cuter_env/bin/python \
  "${OUTAGE_DOCKER_IMAGE:-rkhafizov.cut3r_image}" \
  robust3r-project-page/scripts/outage_candidates.py "$@"
