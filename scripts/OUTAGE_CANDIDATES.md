# Review RGB-outage scenes locally

This workflow generates candidates for you to review before choosing a teaser. It never writes to the project page's HTML or assets. No inference has been run as part of adding this script.

From `CUT3R/robust3r-project-page`:

```bash
# Inventory only: discover sequences without loading weights or running inference.
bash scripts/run_outage_candidates.sh list

# Run every configured dataset and every discovered sequence.
bash scripts/run_outage_candidates.sh run --datasets all
```

The wrapper uses the existing `rkhafizov.cut3r_image`, GPU 0, and a fresh container. Inputs under `/mnt/data/r.khafizov` are mounted read-only at `/workspace/data1`. Outputs go to `CUT3R/eval_results/outage_candidates` on the host. Change the mount with `RGBD_HOST_ROOT=/your/data/parent`, GPU with `OUTAGE_GPU=1`, or image with `OUTAGE_DOCKER_IMAGE=...`. `RGBD_ROOT` and `SCANNET_ROOT` refer to **container paths**. Other CLI paths, including `--output`, also refer to the container.

Serve the saved results from the `CUT3R` directory, then open `http://localhost:8088`:

```bash
python3 -m http.server 8088 --bind 127.0.0.1 --directory eval_results/outage_candidates
```

For a remote host, forward port 8088 with SSH or VS Code. The gallery uses one large viewer with dataset/scene selectors and Previous/Next navigation:

- **Interactive 3D** loads the full saved `final.ply` on demand. Drag to rotate, scroll/pinch to zoom, Shift-drag/right-drag/two-finger drag to pan. Fit/reset, point size and fullscreen controls are available. Arrow keys rotate, +/− zoom, and Home resets. The initial fit uses central bounds to keep outliers from shrinking the scene; every saved point remains available. WebGL is required; no external libraries or internet connection are needed.
- **Video** shows causal map growth, explicit RGB withholding, RGB restoration, and a camera sweep around the **same final outage-run map**. Use normal video controls to pause/seek or enter fullscreen.
- **Images** shows a large contact sheet with three final reconstruction viewpoints and representative actual inputs, followed by separate viewpoints. Click an image to open it separately.
- Download `final.ply` for unrestricted camera navigation in an installed point-cloud viewer, such as CloudCompare or MeshLab.
- Open `run.json` for source frame IDs, outage bounds, checkpoint hash, model settings and rendering details.

To upgrade an existing results folder to this viewer, run `python robust3r-project-page/scripts/outage_candidates.py gallery` from `CUT3R`. This only rebuilds the gallery and copies its viewer script; it does not rerun inference or rendering. Opening the HTML directly also provides video/images, but interactive 3D requires the HTTP server.

`final.npz` and per-view `cloud-*.npz` retain exported predictions for rerendering. Point clouds are confidence-filtered and pixel-subsampled; they are not dense meshes. Video rendering caps the displayed point count, while the PLY retains all voxel-selected exported points.

## Experiment

Defaults: 40 ordered views spread across the full prepared sequence, including its first and last available frames; RGB withheld for selected views **11–30**, depth available throughout, camera pose/intrinsics priors withheld, checkpoint `weights/checkpoint_v64_bcore1.pth`, `cut3r` state update, one fully recurrent pass, no revisits. RGB is masked and its tensor erased during the outage. Withheld RGB is never used for display coloring. Missing-color points use normal-shaded gray; the exporter may retain a received-RGB point in the same display voxel. No appearance transfer, geometry completion, GT alignment or separate clean-run map is used.

The plot framing uses the completed map's central bounds; map growth itself uses only predictions up to the displayed view. Final sweeps hold geometry fixed. Playback timing is illustrative, not model speed. Depth colors use a per-scene 98th-percentile range, recorded in `run.json`. Dataset units and depth sources differ; the gallery is a qualitative selection tool, not a cross-dataset accuracy benchmark.

## Select datasets, scenes and sampling

Edit `scripts/outage_datasets.yaml` for roots or additional prepared datasets. It uses existing evaluation loader targets and kwargs, plus `sample_from` and optional `scene_glob`. Defaults cover 7Scenes (both official splits), NRGBD, both prepared ScanNet layouts, DL3DV, sensor/estimated-depth TUM and Bonn, estimated-depth ScanNet, KITTI odometry, Sintel, Waymo, and the local KITTI depth-selection layout stored under `vkitti`. KITTI odometry defaults to the repo's five evaluation sequences; edit its `sequences` list to include other fully prepared sequences. Arbitrary raw dataset formats need preparation compatible with a loader.

`scene_glob` discovers all matching prepared scene directories for scene-list loaders, overriding the legacy Bonn, Sintel and Waymo subsets. The inventory command shows the actual enumeration. Missing roots and per-scene loading/inference/render errors are reported in the gallery with full details in `error.json`; other scenes continue. The process exits nonzero if any entries failed.

```bash
# Optional small trial before a full sweep: one sequence per dataset.
bash scripts/run_outage_candidates.sh run --limit 1

# Restrict to a dataset and a quoted scene glob.
bash scripts/run_outage_candidates.sh run --datasets 7scenes --scene 'office/*'

# First do a faster contact-sheet/PLY sweep, without encoding videos.
bash scripts/run_outage_candidates.sh run --datasets all --no-video

# Render videos afterwards using saved predictions, with no model/GPU inference.
bash scripts/run_outage_candidates.sh render

# Or render only the scene you chose; use its actual directory from the output.
bash scripts/run_outage_candidates.sh render \
  --run-dir /workspace/cut3r/eval_results/outage_candidates/7scenes/00000-chess_seq-01
```

`sample_from: all` is the default for every dataset. For N available prepared frames and K selected views, positions are `floor(i * (N - 1) / (K - 1))` for i = 0 … K−1. Thus the first and last frames are included, and the step varies by at most one frame. For example, 1,000 available frames produce 40 views about 25–26 frames apart. Selection is deterministic and chronological, based on frame index rather than timestamps. Some prepared datasets have already been subsampled from raw recordings. Sequences with fewer than `--frames` available frames are reported as failures. Output frame numbers refer to selected views; actual source IDs are recorded in `run.json`.

For a deliberate prefix experiment, set an integer `sample_from` or use `--cutoff DATASET=N`; that retains the existing benchmark prefix rule `floor(i * N / K)` and requires at least N available frames. `--cutoff DATASET=all` restores full-sequence sampling.

For different settings, use a separate output directory:

```bash
bash scripts/run_outage_candidates.sh run --datasets 7scenes \
  --frames 60 --outage 0.2 0.8 \
  --output /workspace/cut3r/eval_results/outage_candidates_60
```

Repeat the same command to resume. Completed matching inference runs are reused, and unfinished previews are generated. Incompatible checkpoints, dataset configs or inference/export settings are rejected instead of overwriting completed runs. Input files are assumed unchanged. Failed inference runs can be retried by repeating the command. `--confidence` (default 2.5) and `--stride` (4) affect saved geometry and require new outputs. `--voxel` (0.008 in dataset units, 0 to disable) and `--render-points` (150000) only affect display/export preparation and can be changed with `render`; render never loads the model. Rebuild just the gallery with `gallery`.

Inside an already configured Python environment, invoke `python robust3r-project-page/scripts/outage_candidates.py ...` from `CUT3R` instead of the Docker wrapper. Rendering needs the existing NumPy, Pillow and ffmpeg installation. Run/list additionally use the repo's existing PyTorch, PyYAML and dataset dependencies.

## FFmpeg selection and recovery

The script probes installed encoders and tests encoding one synthetic frame before starting video-enabled inference; incompatible runtime libraries are rejected. It prefers an FFmpeg with `libx264`, including `/usr/bin/ffmpeg` when Conda's FFmpeg lacks x264. If only `libopenh264` is available, it uses that encoder without x264-specific flags. Override with `--ffmpeg /path/to/ffmpeg` or `OUTAGE_FFMPEG`.

If an earlier run failed with `Unrecognized option 'preset'` or `BrokenPipeError`, stop that process and restart the same run command using the updated script. Saved predictions are reused and previews retried; renderer-only script changes no longer invalidate inference runs. To recover only the previews without any model inference, run from the CUT3R root inside Docker:

```bash
python robust3r-project-page/scripts/outage_candidates.py render --ffmpeg /usr/bin/ffmpeg
```

Keep the original `--output` argument if you used a custom output directory. With `--no-video`, no FFmpeg executable is required.
