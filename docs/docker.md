# Docker

The image contains the code, example sequences, Python dependencies, and compiled
CUDA positional-encoding extension. Weights and datasets stay on the host.
Use a Linux host with Docker Compose, an NVIDIA driver supporting CUDA 12.4, and
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).

Docker configuration lives in `docker/`. Run the following commands from the
repository root, using `-f docker/docker-compose.yaml` to select the Compose file.
Download the published checkpoint into `weights/` using the
[installation instructions](../INSTALL.md#installation), then build:

```bash
mkdir -p weights data eval_results checkpoints
export LOCAL_UID="$(id -u)" LOCAL_GID="$(id -g)"
docker compose -f docker/docker-compose.yaml build robust3r
```

Compose runs as this user so output files belong to you. Set `LOCAL_UID` and
`LOCAL_GID` in each shell used to run Compose, or save them in an untracked `.env`
file at the repository root. Without overrides, both default to 1000.

## Inference

```bash
docker compose -f docker/docker-compose.yaml run --rm robust3r bash bash_scripts/inference_robust3r.sh \
  --images-dir example_data/chess/image \
  --depths-dir example_data/chess/depth \
  --poses-dir example_data/chess/pose \
  --intrinsics example_data/chess/intrinsics.txt \
  --prefix-lengths 4 --save-predictions --output-dir eval_results/chess
```

Outputs appear in `eval_results/chess/` on the host. Image AFG + TTT3R is the
default state update. To use another host GPU, prefix a command with
`GPU_DEVICE=1`; the selected GPU appears as `cuda:0` inside the container.
For an interactive shell, run `docker compose -f docker/docker-compose.yaml run --rm robust3r`.

## Data, evaluation, and training

Prepared datasets under `data/` appear as `data/` inside the container.
For example, prepare `data/7scenes/` and run:

```bash
docker compose -f docker/docker-compose.yaml run --rm robust3r bash eval/benchmark/run.sh \
  --datasets 7scenes --scenarios input_modalities \
  --num-views 16 --seq-length 16 --max-batches 1
```

Training uses the same image and the arguments in the [training guide](train.md).
Set the dataset `ROOT` values to locations under `data/`, and prefix the training
command with `docker compose -f docker/docker-compose.yaml run --rm robust3r`. Training checkpoints persist in
`checkpoints/`; Trackio files are stored under that directory as well.
The supplied Compose service exposes one GPU.

Gaussian-rendered training image logs are optional. To include their dependency,
rebuild with `INSTALL_GSPLAT=true docker compose -f docker/docker-compose.yaml build robust3r`. The default image
supports ordinary training and validation without Gaussian rendering. Dataset
preprocessing may need the additional packages listed in [preprocess.md](preprocess.md).

## Host path overrides

Set these variables in the shell or the root `.env` file. Use absolute paths
for custom host directories; the default locations below are relative to the
repository root:

| Variable | Default host path or value | Purpose |
| --- | --- | --- |
| `WEIGHTS_DIR` | `./weights` | Read-only checkpoint input |
| `DATA_DIR` | `./data` | Read-only datasets |
| `OUTPUT_DIR` | `./eval_results` | Writable inference/evaluation outputs |
| `CHECKPOINTS_DIR` | `./checkpoints` | Writable training checkpoints and Trackio logs |
| `GPU_DEVICE` | `0` | Host GPU index or UUID |
| `SHM_SIZE` | `8gb` | Container shared memory for data loading |

Create overridden directories before running Compose. For example,
`DATA_DIR=/path/to/prepared/datasets docker compose -f docker/docker-compose.yaml run --rm robust3r bash`
uses an existing dataset directory. Containers use the code baked into the image;
rebuild after changing source files.
