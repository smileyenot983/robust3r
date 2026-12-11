# Robust3R

Robust3R: Feed-Forward 3D Reconstruction from Unreliable Multimodal Data.

This release provides one Robust3R model, training and preprocessing, image
inference, and a shared robustness benchmark for reconstruction, depth, camera
poses, and runtime. The model, configuration, and memory blocks live in `src/dust3r/architectures/Blind3r.py`.
Legacy configuration names are retained for checkpoint compatibility.

Run commands from the repository root.

## Installation

For a container environment, see [Docker and Compose](docs/docker.md).

Use Python 3.11 and a CUDA-compatible PyTorch environment, then install:

```bash
python -m pip install -r requirements.txt
(cd src/croco/models/curope && python setup.py build_ext --inplace)
```

The RoPE kernel build needs a CUDA toolkit (`nvcc`) whose major version matches
the one PyTorch was built with (12.x for the pinned PyTorch 2.5.1); point
`CUDA_HOME` at a matching toolkit if the system default differs. Without the
compiled kernel, a slower PyTorch implementation is used and a warning is printed.

The supported baseline uses PyTorch 2.5.1, torchvision 0.20.1, Accelerate 1.10.0,
Trackio 0.8.1, and Open3D 0.19.0 on an NVIDIA A40. Dataset-specific preprocessing
packages are described in [preprocess.md](docs/preprocess.md). Gaussian rendering
for optional training image logs additionally requires `gsplat==1.5.3`.

Published weights are available on [Hugging Face](https://huggingface.co/smileyenot983/robust3r).
Download the published checkpoint from the pinned revision and verify its SHA-256:

```bash
mkdir -p weights
curl -fL https://huggingface.co/smileyenot983/robust3r/resolve/38e6d94c3690ce1e0af572aa4aa444c0ddbef4ef/checkpoint_v64_bcore1.pth \
  -o weights/checkpoint_v64_bcore1.pth
echo 'dc5a7704ddb01328f247c93879f4a34973540b7a362220325447fb407741cb22  weights/checkpoint_v64_bcore1.pth' | sha256sum -c -
```

The examples below use the published `weights/checkpoint_v64_bcore1.pth`.
Checkpoints and datasets are distributed separately.

Inference, evaluation, and runtime profiling default to image AFG + TTT3R
(`state_afg_img_ttt3r`). Use
`--model-update-type cut3r`, `ttt3r`, or `state_afg_pose_ttt3r` to select another
state update.

## Inference

Run RGB-only inference on an included four-image 7Scenes sequence:

```bash
bash bash_scripts/inference_robust3r.sh \
  --checkpoint weights/checkpoint_v64_bcore1.pth \
  --images-dir example_data/chess/image \
  --prefix-lengths 4 --output-dir eval_results/example
```

`python demo.py` exposes the same options. Images are processed in lexicographic
order; at least two are required. The default `--scenario auto` selects whichever
depth, pose, and calibration priors you supply; images alone select `rgb_only`.

Depth and calibration can be used without camera poses:

```bash
bash bash_scripts/inference_robust3r.sh \
  --images-dir /data/sequence/images --depths-dir /data/sequence/depths \
  --intrinsics 525,525,320,240 --save-predictions \
  --prefix-lengths 4 --output-dir eval_results/rgb_depth
```

For geometry-conditioned inference, provide matched folders and select a scenario:

```bash
bash bash_scripts/inference_robust3r.sh \
  --checkpoint weights/checkpoint_v64_bcore1.pth \
  --images-dir example_data/chess/image --depths-dir example_data/chess/depth \
  --poses-dir example_data/chess/pose \
  --intrinsics example_data/chess/intrinsics.txt \
  --scenario rgb_depth_poseintr --prefix-lengths 4 --save-predictions \
  --output-dir eval_results/chess
```

The [example data](example_data/README.md) includes `chess` and `redkitchen`,
each with matched RGB, depth, camera poses, and approximate calibration. Native
poses and prepared depth serve as clean priors for demonstration.

Default suffixes are `.color.png`, `.depth.proj.png`, and `.pose.txt`. Depth PNGs
are uint16 millimeters; poses are finite 4x4 camera-to-world matrices. Supply the
actual `fx,fy,cx,cy` at the source RGB resolution when available, or pass
`--intrinsics /path/to/intrinsics.txt` for a shared whitespace-separated 3×3
matrix (`fx 0 cx; 0 fy cy; 0 0 1`). Depth folders,
pose folders, and calibration are independently optional. With no calibration,
an image-centered approximation is used for preparation and is marked as an
absent calibration prior. Explicit `--scenario` values select a particular input
combination or benchmark condition and validate its required inputs.

Outputs are cumulative PLY maps and metadata containing the checkpoint hash, ordered
frames, model settings, and precision. `--prefix-lengths` chooses which maps to
save; otherwise every cumulative map is exported. Add `--save-predictions` to
write `predictions/frame000000.npz`, etc., with `depth` (camera-space Z),
`confidence`, `camera_to_world` (4x4 pose in the PLY reference frame), and
`frame_key`. Depth and confidence are unfiltered float32 maps at the processed
image resolution; PLY confidence and point-count filters do not modify them.
Camera axes follow OpenCV: X right, Y down, Z forward. Confidence retains the
model's original score scale.
These are raw model predictions, with no fitted scale or GT alignment. For example:

```python
import numpy as np
prediction = np.load("eval_results/rgb_depth/predictions/frame000000.npz")
depth = prediction["depth"]
pose = prediction["camera_to_world"]
```

## Training

```bash
CUDA_VISIBLE_DEVICES=0 NUM_PROCESSES=1 \
  bash bash_scripts/train_robust3r.sh \
  pretrained=weights/checkpoint_v64_bcore1.pth resume=null freeze_depth_encoder=True
```

Set `ROBUST3R_DATA_ROOT` (or the override `data_root=...`) to the directory
holding the prepared datasets before training. `--config-name` selects a retained
4-, 16-, or 64-view config. See [training](docs/train.md) and
[preprocessing](docs/preprocess.md).

## Evaluation and runtime

```bash
CHECKPOINT=weights/checkpoint_v64_bcore1.pth \
SEVEN_SCENES_ROOT=/data/7scenes \
  bash eval/benchmark/run.sh --datasets 7scenes \
  --scenarios input_modalities --num-views 16 --seq-length 16

python eval/benchmark/profile_inference.py \
  --checkpoint weights/checkpoint_v64_bcore1.pth \
  --resolution 384 512 --num-views 16 --precision fp32
```

See [evaluation](docs/eval.md) and the [benchmark protocol](eval/benchmark/README.md).
Bash launchers accept `DRY_RUN=1`, `PYTHON=/path/to/python`, and forwarded CLI
arguments. Training and evaluation also accept `NUM_PROCESSES` and
`MAIN_PROCESS_PORT`; `CUDA_VISIBLE_DEVICES` selects GPUs.

## Acknowledgements and license

Based on [CUT3R](https://github.com/CUT3R/CUT3R),
[DUSt3R](https://github.com/naver/dust3r), and [CroCo](https://github.com/naver/croco),
with retained evaluation utilities derived from MonST3R and Spann3R.
The example sequences come from 7Scenes; see their [provenance](example_data/README.md).
Preserve the upstream copyright notices and
terms in [CUT3R LICENSE](LICENSE_CUT3R), [CroCo LICENSE](src/croco/LICENSE), and
[NOTICE](src/croco/NOTICE). Robust3R code and published model weights are licensed
under [CC BY-NC-SA 4.0](LICENSE) (noncommercial).
