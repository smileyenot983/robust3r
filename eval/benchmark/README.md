# Robust3R robustness benchmark

`launch.py` runs Robust3R once per scene/scenario and derives reconstruction,
depth, and trajectory metrics from the same predictions. `profile_inference.py`
separately measures synthetic inference latency, throughput, and GPU memory.

## Start a run

From the repository root:

```bash
bash eval/benchmark/run.sh --list-datasets
bash eval/benchmark/run.sh --list-scenarios

CHECKPOINT=weights/checkpoint_v64_bcore1.pth SEVEN_SCENES_ROOT=/data/7scenes \
  bash eval/benchmark/run.sh \
  --datasets 7scenes --scenarios input_modalities \
  --num-views 16 --seq-length 16 --max-batches 1 \
  --precision fp32 --output-dir eval_results/benchmark/smoke
```

`--max-batches` limits sequences per dataset; both YAMLs default to 50.
Set it to the desired sequence count, or set `run.max_batches: null` in a config
to evaluate every selected sequence. This short run is a regression check,
not a complete benchmark result.

## Data and configuration

`benchmark.yaml` registers prepared 7Scenes and NeuralRGBD sequences with the
settings of the paper's reconstruction runs: 700-frame cutoff, 70 sampled
frames, TF32, and `stairs/seq-01`, `stairs/seq-04` (7Scenes) and `thin_geometry`
(NeuralRGBD) excluded. Set
`SEVEN_SCENES_ROOT` / `NRGBD_ROOT` in the Bash launcher, the corresponding
`PRIORSHIFT_7SCENES_ROOT` / `PRIORSHIFT_NRGBD_ROOT` variables directly, or
`--dataset-root NAME=PATH`. Default roots are `data/7scenes` and `data/nrgbd`.

`benchmark_extra_rgbd.yaml` retains the separate prepared native ScanNet run:
set `PRIORSHIFT_SCANNET_ROOT` or `--dataset-root scannet=PATH`. Its
frame selection (90-frame cutoff, 10 sampled frames) and export settings differ
from the main config;
choose configurations explicitly when reporting results.

The shared loaders also support Bonn, TUM, DL3DV, KITTI, and flat prepared RGB-D-pose
sequences. Register a loader with `target: eval.benchmark.data.ClassName`, `root`,
and dataset-specific `kwargs`. `prep_data/` contains GT preparation utilities;
pass `--source-root`, `--selection-root`, and `--output-root` explicitly
(see each script's `--help`).
`FlatRGBDPose` supports separate model-prior and GT roots, depth divisors, and pose
conventions. When using estimated priors, retain native GT for metrics; do not
score those estimated priors as ground truth. See loader arguments in `data.py`.

Run settings resolve as CLI, environment, YAML, then built-in defaults.
Image AFG + TTT3R (`state_afg_img_ttt3r`) is the default state update for
inference, evaluation, and profiling.
`--model-update-type` selects `ttt3r`, `cut3r`, `state_afg_img_ttt3r`, or
`state_afg_pose_ttt3r`; the AFG variants combine their gate with TTT3R.
To reproduce earlier results, explicitly select the update recorded in that run.
`NUM_PROCESSES`, `CUDA_VISIBLE_DEVICES`, and `MAIN_PROCESS_PORT` control launching.
`PYTHON` selects the interpreter; `DRY_RUN=1` prints the command without execution.

`num_views` is the initial frame cutoff; `seq_length` is the number of frames
sampled from it. Scalars run one pair. Equal-length lists are zipped, with a
scalar broadcast if necessary, into sequential runs under `nvN_slM/`. Use
explicit values for a smoke run. For a sequence-length sweep, set `run.num_views`
and `run.seq_length` to equal lists (for example `[25, 50, 100, 200, 500]`) in a
copy of the config. A multi-pair sweep cannot share one explicit frame manifest.

## Scenarios

| Selector | Evaluation conditions |
| --- | --- |
| `input_modalities` | Clean RGB, depth, and camera combinations; no-RGB modes |
| `sparse_depth` | Camera priors with 0%, 1%, 5%, 25%, or 100% valid depth |
| `corrupted_priors` | Clean, increasing corruption, and incorrect priors |
| `async_priors` | Depth/camera priors delayed by one or two frames |
| `interleaved` | Alternating blocks of RGB-only and prior-only frames |
| `recovery` | Clean reference and a proportional 1:2:1 missing-RGB sequence |

`--scenarios` accepts selectors or concrete names, comma-separated. `all` selects
their ordered union. Frame selection and scenario corruption are deterministic
for a fixed seed. Ground-truth metrics use native GT, not corrupted priors.

## Metrics

| Family | Metrics |
| --- | --- |
| Reconstruction | Accuracy `acc`, completeness `comp`, `chamfer = (acc + comp) / 2`, normal consistency `nc` |
| Metric depth | `depth_abs_rel`, `depth_rmse`, `depth_delta1`; no fitted depth scale |
| Trajectory | Sim(3)-aligned `camera_ate`, `camera_rpe_trans`, `camera_rpe_rot` (degrees) |

Depth metrics use the GT-valid mask. Poses are camera-to-world; model-facing pose
priors are anchored to the first view while absolute GT remains unchanged.
Empty or invalid evaluated geometry raises an error.

`--icp-max-points` caps points for ICP transform estimation;
`--reconstruction-max-points` separately caps points for reconstruction scoring.
Changing caps changes the protocol and can change scores. CUDA runs record
inference-only peak allocated and reserved VRAM, excluding metric computation.

## Reproducibility and outputs

Every run saves `run_description.json` with resolved settings, checkpoint SHA-256,
revision information when available, seed, precision, and scenarios, plus
`manifest.jsonl` with ordered frame labels. Freeze those frames for comparisons:

```bash
# First run: add --manifest-out eval_results/reference_manifest.jsonl
# Subsequent runs: add --manifest eval_results/reference_manifest.jsonl
```

- `robustness_metrics.{csv,jsonl}`: aggregate metrics.
- `robustness_metrics_raw.{csv,jsonl}`: scene/window metrics, one row per metric.
- `robustness_recovery_frames.{csv,jsonl}`: frame metrics for recovery scenarios.
- `presentation/`: compact tables and plot-ready subsets.

`--precision` selects `fp32`, `tf32`, `bf16`, or `fp16`; reduced precision requires
CUDA. Legacy `--amp` / `--no-amp` select FP16 / FP32 when precision is omitted.
Keep precision fixed for quality comparisons and report it alongside runtime.

`--fully-recurrent` processes one view at a time; `--fast-inference` enables
output-preserving absent-prior shortcuts. Both are off in the main config.
`--revisit N` processes N continuous sequence passes and scores only the final
pass; timing covers all passes. Keep these settings fixed in comparisons.

## Exports and profiling

`--save-ply-scenarios`, `--save-depth-scenarios`, and `--save-rgb-images` select
optional exports. PLY confidence filtering and `--save-max-points` affect exported
clouds; metric point caps are controlled separately. Frame manifests identify
source images. `export_prefix_maps.py` is the shared inference/export backend
used by `demo.py` and `bash_scripts/inference_robust3r.sh`.
Standalone inference selects supplied modalities automatically and accepts
depth, poses, and calibration independently. `--save-predictions` additionally
exports per-frame depth, confidence, and camera-to-world poses as NPZ files;
see the [inference examples](../../INSTALL.md#inference).

For synthetic runtime measurements:

```bash
python eval/benchmark/profile_inference.py \
  --checkpoint weights/checkpoint_v64_bcore1.pth \
  --resolution 384 512 --num-views 16 --precision fp32
```

Use the same hardware, resolution, scenario, view count, precision, warm-up, and
repetition settings for comparisons. Model loading and dataset/metric processing
are outside the timed workload.
