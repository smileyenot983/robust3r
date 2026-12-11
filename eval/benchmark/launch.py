import argparse
import copy
import math
import os
import random
import sys
import time
from datetime import timedelta
from pathlib import Path
from typing import Dict, Mapping, Sequence

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
import torch
from accelerate import Accelerator
from accelerate.utils import InitProcessGroupKwargs
from PIL import Image
from torch.utils.data._utils.collate import default_collate
from tqdm import tqdm

from eval.benchmark.blind3r_prior_scenarios import (
    apply_scenario,
    resolve_scenarios,
    scenario_metadata,
    scenario_windows,
)
from eval.benchmark.adapters import (
    create_adapter,
    bool_tensor_like,
    long_tensor_like,
    move_batch_to_device,
)
from eval.benchmark.benchmark_io import (
    expected_manifest_lookup,
    load_manifest,
    make_manifest_entry,
    manifest_indices,
    validate_manifest_entry,
    write_manifest,
    write_run_description,
)
from eval.benchmark.blind3r_result_utils import (
    depth_output_dir,
    metric_rows,
    ply_output_path,
    rgb_output_dir,
    resolve_depth_scenarios,
    resolve_ply_scenarios,
    scenario_seed,
    write_presentation_views,
    write_rows,
)
from eval.benchmark.multitask_metrics import (
    METRIC_NAMES,
    compute_camera_metrics,
    compute_depth_metrics,
    deterministic_subsample_indices,
    symmetric_chamfer_distance,
    voxel_downsample_to_max_points,
)
from eval.benchmark.dataset_registry import (
    SUPPORTED_PRECISIONS,
    build_datasets,
    derive_output_dir,
    load_benchmark_config,
    parse_dataset_names,
    parse_root_overrides,
    resolve_run_sweep_settings,
    resolve_run_settings,
    resolved_dataset_description,
)
from dust3r.inference import inference_precision_context


DEFAULT_BENCHMARK_CONFIG = Path(__file__).with_name("benchmark.yaml")
BYTES_PER_GB = 1024**3
INFERENCE_VRAM_METRIC_NAMES = (
    "inference_peak_vram_allocated_gb",
    "inference_peak_vram_reserved_gb",
)
INFERENCE_VRAM_MAX_METRICS = {
    "inference_peak_vram_allocated_gb": "inference_peak_vram_allocated_max_gb",
    "inference_peak_vram_reserved_gb": "inference_peak_vram_reserved_max_gb",
}
SUMMARY_METRIC_NAMES = frozenset(METRIC_NAMES) | frozenset(
    INFERENCE_VRAM_METRIC_NAMES
) | frozenset(INFERENCE_VRAM_MAX_METRICS.values())
PROCESS_GROUP_TIMEOUT = timedelta(minutes=60)


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def _ply_confidence_threshold(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 1.0:
        raise argparse.ArgumentTypeError(
            "value must be finite and at least 1.0"
        )
    return parsed


def get_args_parser(defaults=None, config_path=None):
    defaults = defaults or resolve_run_settings({"run": {}}, environment={})
    config_path = Path(config_path or DEFAULT_BENCHMARK_CONFIG)
    parser = argparse.ArgumentParser("Blind3r robustness benchmark")
    parser.add_argument(
        "--config",
        "--dataset-config",
        dest="config",
        type=Path,
        default=config_path,
        help="versioned benchmark configuration",
    )
    parser.add_argument(
        "--weights",
        "--checkpoint",
        dest="weights",
        type=str,
        default=defaults["checkpoint"],
        help="checkpoint path",
    )
    parser.add_argument(
        "--model_update_type",
        "--model-update-type",
        dest="model_update_type",
        choices=("cut3r", "ttt3r", "state_afg_img_ttt3r", "state_afg_pose_ttt3r"),
        default=defaults["model_update_type"],
        help="override the checkpoint's recurrent-state update strategy",
    )
    parser.add_argument(
        "--afg_tau",
        "--afg-tau",
        dest="afg_tau",
        type=float,
        default=defaults["afg_tau"],
        help="override the checkpoint's image-AFG threshold",
    )
    parser.add_argument(
        "--afg_pose_tau",
        "--afg-pose-tau",
        dest="afg_pose_tau",
        type=float,
        default=defaults["afg_pose_tau"],
        help="override the checkpoint's pose-AFG threshold",
    )
    parser.add_argument("--device", type=str, default="cuda:0", help="kept for mv_recon CLI compatibility")
    parser.add_argument("--model_name", "--model-name", dest="model_name", default=defaults["model_name"])
    parser.add_argument("--output_root", "--output-root", dest="output_root", default=defaults["output_root"])
    parser.add_argument("--run_name", "--run-name", dest="run_name", default=defaults["run_name"])
    parser.add_argument("--output_dir", "--output-dir", dest="output_dir", default=None)
    parser.add_argument("--datasets", default=defaults["datasets"], help="comma-separated configured dataset names")
    parser.add_argument(
        "--dataset-root",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="override a configured dataset root; may be repeated",
    )
    parser.add_argument("--manifest", type=Path, default=defaults["manifest"], help="frozen input manifest")
    parser.add_argument("--manifest-out", type=Path, default=defaults["manifest_out"])
    parser.add_argument("--list-datasets", action="store_true")
    parser.add_argument("--list-scenarios", action="store_true")
    parser.add_argument("--size", type=int, default=defaults["size"])
    parser.add_argument("--scenarios", default=defaults["scenarios"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument(
        "--num_views",
        "--num-views",
        dest="num_views",
        type=int,
        default=defaults["num_views"],
        help="number of initial scene frames considered",
    )
    parser.add_argument(
        "--seq_length",
        "--seq-length",
        dest="seq_length",
        type=int,
        default=defaults["seq_length"],
        help="number of uniformly sampled frames sent to the model",
    )
    parser.add_argument(
        "--icp_max_points",
        "--icp-max-points",
        dest="icp_max_points",
        type=int,
        default=defaults["icp_max_points"],
        help="maximum valid points per cloud used to estimate the ICP transform",
    )
    parser.add_argument(
        "--reconstruction_max_points",
        "--reconstruction-max-points",
        dest="reconstruction_max_points",
        type=_positive_int,
        default=defaults["reconstruction_max_points"],
        help="maximum valid points per cloud used for final reconstruction metrics",
    )
    parser.add_argument(
        "--max_batches", "--max-batches", dest="max_batches", type=int, default=defaults["max_batches"]
    )
    parser.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=defaults["amp"]
    )
    parser.add_argument(
        "--fully-recurrent",
        action=argparse.BooleanOptionalAction,
        default=defaults["fully_recurrent"],
        help=(
            "encode and decode one view at a time instead of pre-encoding "
            "the complete sequence"
        ),
    )
    parser.add_argument(
        "--fast-inference",
        action=argparse.BooleanOptionalAction,
        default=defaults["fast_inference"],
        help=(
            "enable Blind3r's output-preserving absent-prior skips and disable "
            "model diagnostic collection"
        ),
    )
    parser.add_argument(
        "--revisit",
        type=_positive_int,
        default=defaults["revisit"],
        help=(
            "number of complete sequence passes; recurrent state is updated "
            "through every pass and only the final pass is evaluated"
        ),
    )
    parser.add_argument(
        "--precision",
        choices=SUPPORTED_PRECISIONS,
        default=defaults["precision"],
        help=(
            "inference precision; when omitted, legacy --amp maps to fp16 "
            "and --no-amp maps to strict fp32"
        ),
    )
    parser.add_argument(
        "--save_ply_scenarios",
        "--save-ply-scenarios",
        default=defaults["save_ply_scenarios"],
    )
    parser.add_argument(
        "--save_rgb_images",
        "--save-rgb-images",
        action=argparse.BooleanOptionalAction,
        default=defaults["save_rgb_images"],
        help=(
            "save the selected, model-resolution RGB input frames once per "
            "dataset sample"
        ),
    )
    parser.add_argument(
        "--save_depth_scenarios",
        "--save-depth-scenarios",
        default=defaults["save_depth_scenarios"],
        help=(
            "scenarios whose per-frame predicted and ground-truth depth maps "
            "are saved; use none, all, or a comma-separated scenario list"
        ),
    )
    parser.add_argument(
        "--save_ply_num_samples",
        "--save-ply-num-samples",
        type=int,
        default=defaults["save_ply_num_samples"],
    )
    parser.add_argument(
        "--save_ply_confidence_threshold",
        "--save-ply-confidence-threshold",
        type=_ply_confidence_threshold,
        default=defaults["save_ply_confidence_threshold"],
        help=(
            "minimum cross-view confidence for points in saved PLY clouds; "
            "disabled when null in YAML"
        ),
    )
    parser.add_argument(
        "--save_max_points",
        "--save-max-points",
        type=_positive_int,
        default=defaults["save_max_points"],
        help=(
            "maximum points in each saved combined PLY cloud; oversized clouds "
            "are voxel-downsampled"
        ),
    )
    return parser


def parse_benchmark_args(argv=None, environment=None):
    runs = parse_benchmark_runs(argv=argv, environment=environment)
    if len(runs) != 1:
        raise ValueError(
            "Multiple frame pairs are configured; use parse_benchmark_runs()"
        )
    return runs[0]


def parse_benchmark_runs(argv=None, environment=None):
    environment = os.environ if environment is None else environment
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--config", "--dataset-config", dest="config", type=Path)
    config_parser.add_argument("--num_views", "--num-views", dest="num_views", type=int)
    config_parser.add_argument("--seq_length", "--seq-length", dest="seq_length", type=int)
    selected, _ = config_parser.parse_known_args(raw_argv)
    config_path = selected.config
    if config_path is None:
        config_path = Path(
            environment.get(
                "BENCHMARK_CONFIG",
                environment.get("DATASET_CONFIG", DEFAULT_BENCHMARK_CONFIG),
            )
        )
    config = load_benchmark_config(config_path)
    frame_overrides = {
        key: value
        for key, value in {
            "num_views": selected.num_views,
            "seq_length": selected.seq_length,
        }.items()
        if value is not None
    }
    try:
        frame_runs = resolve_run_sweep_settings(
            config, environment=environment, overrides=frame_overrides
        )
    except ValueError as exc:
        get_args_parser(config_path=config_path).error(str(exc))
    defaults = frame_runs[0]
    parser = get_args_parser(defaults, config_path=config_path)
    args = parser.parse_args(raw_argv)
    precision_cli = any(
        value == "--precision" or value.startswith("--precision=")
        for value in raw_argv
    )
    amp_cli = "--amp" in raw_argv
    no_amp_cli = "--no-amp" in raw_argv
    if precision_cli and amp_cli:
        parser.error("--precision cannot be combined with --amp")
    if precision_cli:
        effective_precision = args.precision
    elif amp_cli or no_amp_cli:
        effective_precision = "fp16" if args.amp else "fp32"
    elif args.precision is not None:
        # Reduced config precisions need CUDA; without it, fall back to the
        # only CPU-supported precision instead of failing a default run.
        effective_precision = (
            args.precision if torch.cuda.is_available() else "fp32"
        )
    else:
        effective_precision = "fp16" if args.amp else "fp32"
    args.precision = effective_precision
    explicit_output_dir = args.output_dir or environment.get("OUTPUT_DIR")
    base_output_dir = Path(derive_output_dir(vars(args), explicit_output_dir))
    if len(frame_runs) > 1 and args.manifest is not None:
        parser.error(
            "--manifest cannot be shared by multiple frame pairs; run each pair "
            "separately with its matching manifest"
        )
    if len(frame_runs) > 1 and args.manifest_out is not None:
        parser.error(
            "--manifest-out cannot name one file for multiple frame pairs; omit "
            "it to write a manifest inside every pair output"
        )
    runs = []
    for frame_run in frame_runs:
        run_args = copy.deepcopy(args)
        run_args.num_views = frame_run["num_views"]
        run_args.seq_length = frame_run["seq_length"]
        if len(frame_runs) == 1:
            run_args.output_dir = str(base_output_dir)
        else:
            run_args.output_dir = str(
                base_output_dir
                / f"nv{run_args.num_views}_sl{run_args.seq_length}"
            )
        runs.append(run_args)
    if args.list_scenarios or args.list_datasets:
        return runs[:1]
    return runs


def _as_float(value):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            return None
        return float(value.detach().float().item())
    if isinstance(value, (float, int, np.floating, np.integer)):
        return float(value)
    return None


def validate_precision_device(precision, device):
    """Reject mislabeled non-FP32 CPU benchmark runs."""
    device_type = torch.device(device).type
    if device_type != "cuda" and precision != "fp32":
        raise ValueError(
            f"precision={precision!r} requires CUDA; CPU benchmark runs only "
            "support strict fp32"
        )


class MetricAccumulator:
    def __init__(self):
        self._sums: Dict[str, float] = {}
        self._counts: Dict[str, int] = {}
        self._maxima: Dict[str, float] = {}

    def update_metrics(self, values: Mapping[str, object]) -> None:
        for key, value in values.items():
            parsed = _as_float(value)
            if parsed is None:
                continue
            self._sums[key] = self._sums.get(key, 0.0) + parsed
            self._counts[key] = self._counts.get(key, 0) + 1
            self._maxima[key] = max(self._maxima.get(key, parsed), parsed)

    def averages(self) -> Dict[str, float]:
        return {
            key: self._sums[key] / max(self._counts[key], 1)
            for key in sorted(self._sums)
        }

    def maximum(self, key: str):
        return self._maxima.get(key)


def _reset_inference_vram_stats(device) -> bool:
    """Reset CUDA peaks after prior work completes; return whether measurement is active."""
    if getattr(device, "type", None) != "cuda":
        return False
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    return True


def _read_inference_vram_stats(device, enabled: bool) -> Dict[str, float]:
    """Read per-process inference peaks in GB after all queued CUDA work completes."""
    if not enabled:
        return {}
    torch.cuda.synchronize(device)
    return {
        "inference_peak_vram_allocated_gb": float(
            torch.cuda.max_memory_allocated(device) / BYTES_PER_GB
        ),
        "inference_peak_vram_reserved_gb": float(
            torch.cuda.max_memory_reserved(device) / BYTES_PER_GB
        ),
    }


def _gather_records(accelerator: Accelerator, records):
    """Gather picklable per-scene records without tensor shape constraints."""
    if accelerator.num_processes == 1:
        return list(records)
    gathered = [None for _ in range(accelerator.num_processes)]
    torch.distributed.all_gather_object(gathered, list(records))
    return [record for shard in gathered for record in shard]


def _clone_batch(batch: Sequence[dict]) -> list[dict]:
    cloned = []
    for view in batch:
        new_view = {}
        for key, value in view.items():
            if isinstance(value, torch.Tensor):
                new_view[key] = value.clone()
            else:
                new_view[key] = copy.deepcopy(value)
        cloned.append(new_view)
    return cloned


def _ensure_blind3r_fields(batch: Sequence[dict]) -> None:
    for view in batch:
        batch_size = view["img"].shape[0]
        scalar_ref = view.get("img_mask")
        if not isinstance(scalar_ref, torch.Tensor):
            scalar_ref = torch.ones(batch_size, dtype=torch.bool, device=view["img"].device)

        if "img_mask" not in view:
            view["img_mask"] = bool_tensor_like(True, scalar_ref)
        else:
            view["img_mask"] = view["img_mask"].to(device=view["img"].device, dtype=torch.bool).view(batch_size)

        if "ray_mask" not in view:
            view["ray_mask"] = bool_tensor_like(False, view["img_mask"])
        else:
            view["ray_mask"] = view["ray_mask"].to(device=view["img"].device, dtype=torch.bool).view(batch_size)

        for key in ("pose_present", "intrinsics_present", "depth_present"):
            if key not in view:
                view[key] = bool_tensor_like(True, view["img_mask"])
            else:
                view[key] = view[key].to(device=view["img"].device, dtype=torch.bool).view(batch_size)

        if "is_metric" not in view:
            view["is_metric"] = bool_tensor_like(True, view["img_mask"])
        else:
            view["is_metric"] = view["is_metric"].to(device=view["img"].device, dtype=torch.bool).view(batch_size)
        if "is_metric_scale" not in view:
            view["is_metric_scale"] = view["is_metric"].clone()
        else:
            view["is_metric_scale"] = view["is_metric_scale"].to(
                device=view["img"].device,
                dtype=torch.bool,
            ).view(batch_size)

        for key in ("camera_only", "depth_only", "single_view"):
            if key not in view:
                view[key] = bool_tensor_like(False, view["img_mask"])
            else:
                view[key] = view[key].to(device=view["img"].device, dtype=torch.bool).view(batch_size)

        if "sky_mask" not in view:
            view["sky_mask"] = torch.zeros_like(view["valid_mask"], dtype=torch.bool)
        else:
            view["sky_mask"] = view["sky_mask"].to(device=view["img"].device, dtype=torch.bool)

        if "camera_pose_noised" not in view:
            view["camera_pose_noised"] = view["camera_pose"].clone()
        if "camera_intrinsics_noised" not in view:
            view["camera_intrinsics_noised"] = view["camera_intrinsics"].clone()
        if "depthmap_noised" not in view:
            view["depthmap_noised"] = view["depthmap"].clone()

        view["pose_prior_case"] = long_tensor_like(1, view["img_mask"])
        view["intrinsics_prior_case"] = long_tensor_like(1, view["img_mask"])
        view["depth_prior_case"] = long_tensor_like(1, view["img_mask"])


def _save_ply(filepath: Path, vertices: np.ndarray, colors: np.ndarray) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    header = "ply\nformat ascii 1.0\n"
    header += f"element vertex {len(vertices)}\n"
    header += "property float x\nproperty float y\nproperty float z\n"
    header += "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
    colors_u8 = (colors * 255).clip(0, 255).astype(np.uint8)
    temporary_path = filepath.with_name(f".{filepath.name}.tmp-{os.getpid()}")
    try:
        np.savetxt(
            temporary_path,
            np.hstack([vertices, colors_u8]),
            fmt="%.4f %.4f %.4f %d %d %d",
            header=header,
            comments="",
        )
        os.replace(temporary_path, filepath)
    finally:
        temporary_path.unlink(missing_ok=True)


def _save_predicted_ply_samples(
    *,
    output_dir: Path,
    dataset_name: str,
    scenario: str,
    data_idx: int,
    batch: Sequence[dict],
    preds: Sequence[dict],
    num_samples: int,
    confidence_threshold: float | None = None,
    max_points: int | None = None,
) -> int:
    if num_samples <= 0 or not preds or "pts3d_in_other_view" not in preds[0]:
        return 0
    batch_size = int(preds[0]["pts3d_in_other_view"].shape[0])
    saved = 0
    for sample_idx in range(min(num_samples, batch_size)):
        scene_pts = []
        scene_colors = []
        for view_idx, pred in enumerate(preds):
            pts = pred["pts3d_in_other_view"][sample_idx].detach().cpu().numpy()
            img_tensor = batch[view_idx]["img"][sample_idx].detach().cpu()
            rgb = (img_tensor.permute(1, 2, 0).numpy() + 1.0) * 0.5
            finite_points = np.isfinite(pts).all(axis=-1)
            point_norms = np.zeros(pts.shape[:-1], dtype=np.float32)
            point_norms[finite_points] = np.linalg.norm(
                pts[finite_points], axis=-1
            )
            valid_mask = (
                finite_points
                & np.isfinite(rgb).all(axis=-1)
                & (point_norms > 1e-6)
            )
            if confidence_threshold is not None:
                if "conf" not in pred:
                    raise KeyError(
                        f"PLY export prediction {view_idx} is missing 'conf' "
                        "while confidence filtering is enabled"
                    )
                confidence = (
                    pred["conf"][sample_idx].detach().float().cpu().numpy()
                )
                if confidence.shape != valid_mask.shape:
                    raise ValueError(
                        f"PLY export confidence shape mismatch at view {view_idx}: "
                        f"{confidence.shape} != {valid_mask.shape}"
                    )
                valid_mask &= np.isfinite(confidence)
                valid_mask &= confidence > confidence_threshold
            if valid_mask.any():
                scene_pts.append(pts[valid_mask])
                scene_colors.append(rgb[valid_mask])
        if not scene_pts:
            continue
        vertices = np.concatenate(scene_pts, axis=0)
        colors = np.concatenate(scene_colors, axis=0)
        vertices, colors = voxel_downsample_to_max_points(
            vertices,
            colors,
            max_points,
        )
        _save_ply(
            ply_output_path(output_dir, dataset_name, scenario, data_idx, sample_idx),
            vertices,
            colors,
        )
        saved += 1
    return saved


def _atomic_save_png(filepath: Path, image: np.ndarray) -> None:
    filepath.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = filepath.with_name(f".{filepath.name}.tmp-{os.getpid()}")
    try:
        Image.fromarray(image, mode="RGB").save(temporary_path, format="PNG")
        os.replace(temporary_path, filepath)
    finally:
        temporary_path.unlink(missing_ok=True)


def _save_rgb_samples(
    *,
    output_dir: Path,
    dataset_name: str,
    data_idx: int,
    batch: Sequence[dict],
) -> int:
    if not batch:
        return 0

    batch_size = None
    rgb_views = []
    for view_idx, view in enumerate(batch):
        image = view.get("img")
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"RGB export view {view_idx} is missing tensor 'img'")
        if image.ndim != 4 or image.shape[1] != 3:
            raise ValueError(
                "RGB export expects [B,3,H,W] tensors, "
                f"got {tuple(image.shape)} at view {view_idx}"
            )
        if batch_size is None:
            batch_size = int(image.shape[0])
        elif image.shape[0] != batch_size:
            raise ValueError("RGB export views have inconsistent batch sizes")
        rgb_views.append(
            torch.round((image.detach().float().cpu() + 1.0) * 127.5)
            .clamp(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .numpy()
        )

    saved = 0
    for sample_idx in range(batch_size or 0):
        sample_dir = rgb_output_dir(
            output_dir,
            dataset_name,
            data_idx,
            sample_idx,
        )
        for view_idx, rgb in enumerate(rgb_views):
            _atomic_save_png(
                sample_dir / f"frame{view_idx:04d}.png",
                rgb[sample_idx],
            )
            saved += 1
    return saved


def _depth_visualization_range(
    ground_truth: np.ndarray, valid_mask: np.ndarray
) -> tuple[float, float]:
    valid_values = ground_truth[
        valid_mask & np.isfinite(ground_truth) & (ground_truth > 0)
    ]
    if valid_values.size == 0:
        raise ValueError("depth frame has no finite positive ground-truth pixels")
    lower, upper = np.quantile(valid_values, (0.01, 0.99))
    lower = float(lower)
    upper = float(upper)
    if upper <= lower:
        upper = lower + max(abs(lower) * 1e-6, 1e-6)
    return lower, upper


def _colorize_depth(
    values: np.ndarray,
    valid_mask: np.ndarray,
    value_range: tuple[float, float],
    *,
    cmap_name: str,
) -> np.ndarray:
    from dust3r.viz import colorize

    height, width = values.shape
    sanitized = np.where(valid_mask, values, value_range[0]).astype(
        np.float32, copy=False
    )
    visualization = (
        colorize(
            torch.from_numpy(sanitized),
            cmap_name=cmap_name,
            range=value_range,
            append_cbar=True,
        )
        .detach()
        .cpu()
        .numpy()
    )
    visualization[:height, :width][~valid_mask] = 1.0
    return np.rint(visualization * 255.0).clip(0, 255).astype(np.uint8)


def _save_predicted_depth_samples(
    *,
    output_dir: Path,
    dataset_name: str,
    scenario: str,
    data_idx: int,
    batch: Sequence[dict],
    preds: Sequence[dict],
) -> int:
    if len(batch) != len(preds):
        raise ValueError(
            f"Depth export received {len(batch)} views and {len(preds)} predictions"
        )
    if not preds:
        return 0

    saved = 0
    batch_size = None
    for view_idx, (view, prediction) in enumerate(zip(batch, preds)):
        if "pts3d_in_self_view" not in prediction:
            raise KeyError(
                f"Depth export prediction {view_idx} is missing "
                "'pts3d_in_self_view'"
            )
        predicted = (
            prediction["pts3d_in_self_view"][..., 2]
            .detach()
            .float()
            .cpu()
            .numpy()
        )
        ground_truth = view["depthmap"].detach().float().cpu().numpy()
        valid = view["valid_mask"].detach().cpu().numpy().astype(bool)
        if predicted.shape != ground_truth.shape or valid.shape != ground_truth.shape:
            raise ValueError(
                f"Depth export shape mismatch at view {view_idx}: "
                f"prediction={predicted.shape}, ground_truth={ground_truth.shape}, "
                f"valid={valid.shape}"
            )
        if predicted.ndim != 3:
            raise ValueError(
                f"Depth export expects [B,H,W] arrays, got {predicted.shape}"
            )
        if batch_size is None:
            batch_size = predicted.shape[0]
        elif predicted.shape[0] != batch_size:
            raise ValueError("Depth export views have inconsistent batch sizes")

        for sample_idx in range(predicted.shape[0]):
            predicted_frame = predicted[sample_idx].astype(
                np.float32, copy=False
            )
            ground_truth_frame = ground_truth[sample_idx].astype(
                np.float32, copy=False
            )
            valid_frame = valid[sample_idx]
            depth_range = _depth_visualization_range(
                ground_truth_frame, valid_frame
            )
            gt_display_mask = (
                valid_frame
                & np.isfinite(ground_truth_frame)
                & (ground_truth_frame > 0)
            )
            pred_display_mask = (
                gt_display_mask
                & np.isfinite(predicted_frame)
                & (predicted_frame > 0)
            )
            absolute_error = np.abs(predicted_frame - ground_truth_frame)
            error_range = (0.0, depth_range[1] - depth_range[0])
            sample_dir = depth_output_dir(
                output_dir,
                dataset_name,
                scenario,
                data_idx,
                sample_idx,
            )
            frame_stem = f"frame{view_idx:04d}"
            _atomic_save_png(
                sample_dir / f"{frame_stem}_pred.png",
                _colorize_depth(
                    predicted_frame,
                    pred_display_mask,
                    depth_range,
                    cmap_name="jet",
                ),
            )
            _atomic_save_png(
                sample_dir / f"{frame_stem}_gt.png",
                _colorize_depth(
                    ground_truth_frame,
                    gt_display_mask,
                    depth_range,
                    cmap_name="jet",
                ),
            )
            _atomic_save_png(
                sample_dir / f"{frame_stem}_abs_error.png",
                _colorize_depth(
                    absolute_error,
                    pred_display_mask,
                    error_range,
                    cmap_name="magma",
                ),
            )
            saved += 1
    return saved


def _build_reconstruction_criterion():
    from eval.benchmark.criterion import L21, Regr3D_t_ScaleShiftInv

    return Regr3D_t_ScaleShiftInv(L21, norm_mode=False, gt_scale=True)


def _reconstruction_threshold(dataset_name: str) -> float:
    return 100.0 if "DTU" in dataset_name else 0.1


def _compute_reconstruction_metrics(
    reconstruction_criterion,
    batch,
    preds,
    dataset_name: str,
    icp_max_points: int,
    reconstruction_max_points: int,
) -> Dict[str, float]:
    import open3d as o3d
    from dust3r.utils.geometry import geotrf
    from eval.benchmark.reconstruction_metrics import accuracy, completion

    # The scale/shift-invariant criterion normalizes point tensors in place.
    # Clone prediction tensors so repeated window/frame metrics and PLY export
    # always see the original model output.
    metric_preds = [
        {
            key: value.clone() if isinstance(value, torch.Tensor) else value
            for key, value in prediction.items()
        }
        for prediction in preds
    ]
    gt_pts, pred_pts, _, _, masks, _ = reconstruction_criterion.get_all_pts3d_t(
        batch, metric_preds
    )
    in_camera1 = batch[0]["camera_pose"][0].detach().cpu()

    pts_all = []
    pts_gt_all = []
    masks_all = []
    for pred_pt, gt_pt, mask in zip(pred_pts, gt_pts, masks):
        mask_np = mask.detach().cpu().numpy()[0]
        pred_np = pred_pt.detach().cpu().numpy()[0]
        gt_np = gt_pt.detach().cpu().numpy()[0]

        pred_np = geotrf(in_camera1, pred_np)
        gt_np = geotrf(in_camera1, gt_np)
        pts_all.append(pred_np[None, ...])
        pts_gt_all.append(gt_np[None, ...])
        masks_all.append(mask_np[None, ...])

    pts_all = np.concatenate(pts_all, axis=0)
    pts_gt_all = np.concatenate(pts_gt_all, axis=0)
    masks_all = np.concatenate(masks_all, axis=0)

    pts_all_masked = pts_all[masks_all > 0]
    pts_gt_all_masked = pts_gt_all[masks_all > 0]
    if len(pts_all_masked) == 0 or len(pts_gt_all_masked) == 0:
        raise ValueError("Reconstruction evaluation has no valid points")
    if not np.isfinite(pts_all_masked).all() or not np.isfinite(pts_gt_all_masked).all():
        raise ValueError("Reconstruction evaluation contains non-finite points")

    reconstruction_indices = deterministic_subsample_indices(
        len(pts_all_masked), reconstruction_max_points
    )
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(
        pts_all_masked[reconstruction_indices].reshape(-1, 3)
    )

    pcd_gt = o3d.geometry.PointCloud()
    pcd_gt.points = o3d.utility.Vector3dVector(
        pts_gt_all_masked[reconstruction_indices].reshape(-1, 3)
    )

    icp_indices = deterministic_subsample_indices(
        len(pts_all_masked), icp_max_points
    )
    if np.array_equal(icp_indices, reconstruction_indices):
        icp_pcd = pcd
        icp_pcd_gt = pcd_gt
    else:
        icp_pcd = o3d.geometry.PointCloud()
        icp_pcd.points = o3d.utility.Vector3dVector(
            pts_all_masked[icp_indices].reshape(-1, 3)
        )
        icp_pcd_gt = o3d.geometry.PointCloud()
        icp_pcd_gt.points = o3d.utility.Vector3dVector(
            pts_gt_all_masked[icp_indices].reshape(-1, 3)
        )

    reg_p2p = o3d.pipelines.registration.registration_icp(
        icp_pcd,
        icp_pcd_gt,
        _reconstruction_threshold(dataset_name),
        np.eye(4),
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
    )
    pcd = pcd.transform(reg_p2p.transformation)
    pcd.estimate_normals()
    pcd_gt.estimate_normals()

    gt_normal = np.asarray(pcd_gt.normals)
    pred_normal = np.asarray(pcd.normals)
    acc, _, nc1, _ = accuracy(pcd_gt.points, pcd.points, gt_normal, pred_normal)
    comp, _, nc2, _ = completion(pcd_gt.points, pcd.points, gt_normal, pred_normal)
    return {
        "acc": acc,
        "comp": comp,
        "chamfer": symmetric_chamfer_distance(acc, comp),
        "nc": (nc1 + nc2) / 2.0,
    }


def _compute_multitask_metrics(
    reconstruction_criterion,
    batch,
    preds,
    dataset_name: str,
    icp_max_points: int,
    reconstruction_max_points: int,
) -> Dict[str, float]:
    metrics = _compute_reconstruction_metrics(
        reconstruction_criterion,
        batch,
        preds,
        dataset_name,
        icp_max_points,
        reconstruction_max_points,
    )
    metrics.update(compute_depth_metrics(batch, preds))
    metrics.update(compute_camera_metrics(batch, preds))
    missing = set(METRIC_NAMES) - set(metrics)
    if missing:
        raise RuntimeError(f"Missing Robust3R metrics: {sorted(missing)}")
    return {name: float(metrics[name]) for name in METRIC_NAMES}


def _compute_frame_metrics(
    reconstruction_criterion,
    batch,
    preds,
    dataset_name: str,
    icp_max_points: int,
    reconstruction_max_points: int,
):
    """Per-frame recovery metrics; single-frame camera trajectory metrics are undefined."""
    rows = []
    for frame_index in range(len(batch)):
        frame_batch = [batch[frame_index]]
        frame_preds = [preds[frame_index]]
        metrics = _compute_reconstruction_metrics(
            reconstruction_criterion,
            frame_batch,
            frame_preds,
            dataset_name,
            icp_max_points,
            reconstruction_max_points,
        )
        metrics.update(compute_depth_metrics(frame_batch, frame_preds))
        rows.append((frame_index, metrics))
    return rows


@torch.no_grad()
def main(args):
    scenarios = resolve_scenarios(args.scenarios)
    dataset_config = load_benchmark_config(args.config)
    available_datasets = list(dataset_config["datasets"])

    if args.list_scenarios:
        print("\n".join(resolve_scenarios("all")))
    if args.list_datasets:
        print("\n".join(available_datasets))
    if args.list_scenarios or args.list_datasets:
        return

    selected_datasets = parse_dataset_names(args.datasets, available_datasets)
    root_overrides = parse_root_overrides(args.dataset_root, available_datasets)
    resolved_datasets = resolved_dataset_description(
        dataset_config, selected_datasets, root_overrides
    )
    resolved_benchmark_config = {
        "version": 2,
        "run": {
            "model_name": args.model_name,
            "checkpoint": args.weights,
            "model_update_type": args.model_update_type,
            "afg_tau": args.afg_tau,
            "afg_pose_tau": args.afg_pose_tau,
            "output_root": args.output_root,
            "run_name": args.run_name,
            "datasets": args.datasets,
            "scenarios": args.scenarios,
            "size": args.size,
            "num_views": args.num_views,
            "seq_length": args.seq_length,
            "icp_max_points": args.icp_max_points,
            "reconstruction_max_points": args.reconstruction_max_points,
            "seed": args.seed,
            "max_batches": args.max_batches,
            "amp": args.amp,
            "fast_inference": args.fast_inference,
            "fully_recurrent": args.fully_recurrent,
            "revisit": args.revisit,
            "precision": args.precision,
            "manifest": str(args.manifest) if args.manifest is not None else None,
            "manifest_out": str(args.manifest_out) if args.manifest_out is not None else None,
            "save_rgb_images": args.save_rgb_images,
            "save_ply_scenarios": args.save_ply_scenarios,
            "save_depth_scenarios": args.save_depth_scenarios,
            "save_ply_num_samples": args.save_ply_num_samples,
            "save_ply_confidence_threshold": args.save_ply_confidence_threshold,
            "save_max_points": args.save_max_points,
        },
        "datasets": resolved_datasets,
    }
    expected_manifest = load_manifest(args.manifest, selected_datasets)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    accelerator = Accelerator(
        kwargs_handlers=[InitProcessGroupKwargs(timeout=PROCESS_GROUP_TIMEOUT)]
    )
    device = accelerator.device
    validate_precision_device(args.precision, device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    save_ply_scenarios = resolve_ply_scenarios(args.save_ply_scenarios, scenarios)
    save_depth_scenarios = resolve_depth_scenarios(
        args.save_depth_scenarios, scenarios
    )
    datasets_all = build_datasets(
        dataset_config,
        selected_datasets,
        root_overrides,
        size=args.size,
        num_views=args.num_views,
        seq_length=args.seq_length,
    )
    adapter = create_adapter(
        args.model_name,
        args.weights,
        device,
        model_update_type=args.model_update_type,
        afg_tau=args.afg_tau,
        afg_pose_tau=args.afg_pose_tau,
        fast_inference=args.fast_inference,
        fully_recurrent=args.fully_recurrent,
        revisit=args.revisit,
    )
    resolved_benchmark_config["run"].update(adapter.model_settings())
    reconstruction_criterion = _build_reconstruction_criterion()

    if accelerator.is_main_process:
        write_run_description(
            output_dir / "run_description.json",
            args=args,
            datasets=resolved_datasets,
            scenarios=scenarios,
            repo_path=Path(__file__).resolve().parents[2],
            resolved_config=resolved_benchmark_config,
        )

    if accelerator.is_main_process:
        print(f"Benchmark: Blind3r-Robustness")
        print(f"Datasets: {','.join(selected_datasets)}")
        print(f"Scenarios: {','.join(scenarios)}")
        print(f"Revisit: {args.revisit}")
        print(f"Fast inference: {args.fast_inference}")
        print(f"Precision: {args.precision}")
        print(f"Output: {output_dir}")

    aggregate_rows = []
    raw_rows = []
    recovery_frame_rows = []
    resolved_manifest_entries = []
    for name_data, dataset in datasets_all.items():
        save_path = output_dir / name_data
        save_path.mkdir(parents=True, exist_ok=True)
        log_file = save_path / f"logs_{accelerator.process_index}.txt"
        log_file.write_text("", encoding="utf-8")
        if accelerator.is_main_process:
            (save_path / "logs_all.txt").write_text("", encoding="utf-8")

        all_indices = manifest_indices(expected_manifest, name_data, len(dataset))
        if args.max_batches is not None:
            all_indices = all_indices[: args.max_batches]
        expected_entries = expected_manifest_lookup(expected_manifest, name_data)
        with accelerator.split_between_processes(all_indices) as idxs:
            idxs = list(idxs)

            for scenario_index, scenario in enumerate(scenarios):
                metadata = {
                    **scenario_metadata(scenario),
                    "precision": args.precision,
                }
                local_records = []
                local_frame_records = []
                local_manifest_entries = []

                for data_idx in tqdm(idxs, desc=f"{name_data}/{scenario}"):
                    raw_batch = default_collate([dataset[data_idx]])
                    if len(raw_batch) != args.seq_length:
                        raise ValueError(
                            f"{name_data}[{data_idx}] has {len(raw_batch)} views; "
                            f"expected --seq_length={args.seq_length}"
                        )
                    raw_batch = list(raw_batch)
                    if scenario_index == 0:
                        manifest_entry = make_manifest_entry(
                            name_data, int(data_idx), raw_batch, args.seq_length
                        )
                        if expected_manifest is not None:
                            validate_manifest_entry(
                                manifest_entry, expected_entries[int(data_idx)]
                            )
                        local_manifest_entries.append(manifest_entry)
                    if args.save_rgb_images and scenario_index == 0:
                        _save_rgb_samples(
                            output_dir=output_dir,
                            dataset_name=name_data,
                            data_idx=int(data_idx),
                            batch=raw_batch,
                        )
                    move_batch_to_device(raw_batch, device)
                    _ensure_blind3r_fields(raw_batch)

                    batch = _clone_batch(raw_batch)
                    applied_seed = scenario_seed(args.seed, scenario, int(data_idx))
                    apply_scenario(batch, scenario, seed=applied_seed)

                    measure_vram = _reset_inference_vram_stats(device)
                    start_time = time.time()
                    with inference_precision_context(args.precision, device):
                        output = adapter.predict(batch)
                    if getattr(device, "type", None) == "cuda":
                        torch.cuda.synchronize(device)
                    elapsed = time.time() - start_time
                    inference_vram_metrics = _read_inference_vram_stats(
                        device, measure_vram
                    )
                    preds = output.predictions
                    batch = output.views

                    try:
                        scene_metrics = _compute_multitask_metrics(
                            reconstruction_criterion,
                            batch,
                            preds,
                            name_data,
                            args.icp_max_points,
                            args.reconstruction_max_points,
                        )
                        scene_metrics.update(inference_vram_metrics)
                    except Exception as exc:
                        raise RuntimeError(
                            f"Metric failure for dataset={name_data}, scenario={scenario}, "
                            f"data_idx={data_idx}"
                        ) from exc
                    local_records.append(
                        {"data_idx": int(data_idx), "window": "", "metrics": scene_metrics}
                    )

                    # Dataset indices are disjoint across workers, and data_idx is
                    # part of the filename, so every rank can safely persist its
                    # own predictions.
                    if scenario in save_ply_scenarios:
                        _save_predicted_ply_samples(
                            output_dir=output_dir,
                            dataset_name=name_data,
                            scenario=scenario,
                            data_idx=int(data_idx),
                            batch=batch,
                            preds=preds,
                            num_samples=args.save_ply_num_samples,
                            confidence_threshold=args.save_ply_confidence_threshold,
                            max_points=args.save_max_points,
                        )
                    if scenario in save_depth_scenarios:
                        _save_predicted_depth_samples(
                            output_dir=output_dir,
                            dataset_name=name_data,
                            scenario=scenario,
                            data_idx=int(data_idx),
                            batch=batch,
                            preds=preds,
                        )

                    for window, (start, end) in scenario_windows(
                        scenario, num_views=len(batch)
                    ).items():
                        window_metrics = _compute_multitask_metrics(
                            reconstruction_criterion,
                            list(batch[start:end]),
                            list(preds[start:end]),
                            name_data,
                            args.icp_max_points,
                            args.reconstruction_max_points,
                        )
                        local_records.append(
                            {
                                "data_idx": int(data_idx),
                                "window": window,
                                "metrics": window_metrics,
                            }
                        )

                    if scenario.startswith("recovery_"):
                        for frame_index, frame_metrics in _compute_frame_metrics(
                            reconstruction_criterion,
                            batch,
                            preds,
                            name_data,
                            args.icp_max_points,
                            args.reconstruction_max_points,
                        ):
                            local_frame_records.append(
                                {
                                    "data_idx": int(data_idx),
                                    "frame_index": frame_index,
                                    "metrics": frame_metrics,
                                }
                            )

                    with log_file.open("a", encoding="utf-8") as handle:
                        vram_summary = "".join(
                            f", {name}: {scene_metrics[name]:.6f}"
                            for name in INFERENCE_VRAM_METRIC_NAMES
                            if name in scene_metrics
                        )
                        handle.write(
                            f"Idx: {data_idx}, Scenario: {scenario}, "
                            f"Acc: {scene_metrics['acc']}, "
                            f"Comp: {scene_metrics['comp']}, "
                            f"Chamfer: {scene_metrics['chamfer']}, "
                            f"NC: {scene_metrics['nc']}, "
                            f"AbsRel: {scene_metrics['depth_abs_rel']}, "
                            f"ATE: {scene_metrics['camera_ate']}, "
                            f"Time: {elapsed:.4f}{vram_summary}\n"
                        )
                    torch.cuda.empty_cache()

                gathered_records = _gather_records(accelerator, local_records)
                gathered_frame_records = _gather_records(accelerator, local_frame_records)
                gathered_manifest_entries = _gather_records(
                    accelerator, local_manifest_entries
                )
                if accelerator.is_main_process:
                    if scenario_index == 0:
                        resolved_manifest_entries.extend(gathered_manifest_entries)
                    accumulators: Dict[str, MetricAccumulator] = {}
                    for record in gathered_records:
                        window = str(record["window"])
                        accumulator = accumulators.setdefault(window, MetricAccumulator())
                        accumulator.update_metrics(record["metrics"])
                        raw_rows.extend(
                            metric_rows(
                                record["metrics"],
                                dataset=name_data,
                                scenario=scenario,
                                window=window,
                                checkpoint=args.weights,
                                size=args.size,
                                seed=args.seed,
                                metadata=metadata,
                                scope="scene",
                                data_idx=record["data_idx"],
                            )
                        )

                    for record in gathered_frame_records:
                        recovery_frame_rows.extend(
                            metric_rows(
                                record["metrics"],
                                dataset=name_data,
                                scenario=scenario,
                                window="",
                                checkpoint=args.weights,
                                size=args.size,
                                seed=args.seed,
                                metadata=metadata,
                                scope="frame",
                                data_idx=record["data_idx"],
                                frame_index=record["frame_index"],
                            )
                        )

                    for window, accumulator in accumulators.items():
                        stats = accumulator.averages()
                        for mean_name, max_name in INFERENCE_VRAM_MAX_METRICS.items():
                            maximum = accumulator.maximum(mean_name)
                            if maximum is not None:
                                stats[max_name] = maximum
                        aggregate_rows.extend(
                            metric_rows(
                                stats,
                                dataset=name_data,
                                scenario=scenario,
                                window=window,
                                checkpoint=args.weights,
                                size=args.size,
                                seed=args.seed,
                                metadata=metadata,
                            )
                        )
                        label = scenario if not window else f"{scenario}/{window}"
                        summary = ", ".join(
                            f"{k}={v:.6g}"
                            for k, v in stats.items()
                            if k in SUMMARY_METRIC_NAMES
                        )
                        with (save_path / "logs_all.txt").open("a", encoding="utf-8") as handle:
                            handle.write(f"{label}: {summary}\n")

    accelerator.wait_for_everyone()
    if accelerator.is_main_process:
        csv_path = output_dir / "robustness_metrics.csv"
        jsonl_path = output_dir / "robustness_metrics.jsonl"
        raw_csv_path = output_dir / "robustness_metrics_raw.csv"
        raw_jsonl_path = output_dir / "robustness_metrics_raw.jsonl"
        frame_csv_path = output_dir / "robustness_recovery_frames.csv"
        frame_jsonl_path = output_dir / "robustness_recovery_frames.jsonl"
        write_rows(aggregate_rows, csv_path, jsonl_path)
        write_rows(raw_rows, raw_csv_path, raw_jsonl_path)
        write_rows(recovery_frame_rows, frame_csv_path, frame_jsonl_path)
        manifest_out = args.manifest_out or (output_dir / "manifest.jsonl")
        write_manifest(resolved_manifest_entries, manifest_out)
        write_presentation_views(
            aggregate_rows,
            output_dir / "presentation",
            recovery_frame_rows=recovery_frame_rows,
        )
        print(f"Wrote {csv_path}")
        print(f"Wrote {raw_csv_path}")
        print(f"Wrote {frame_csv_path}")
        print(f"Wrote {manifest_out}")


if __name__ == "__main__":
    for benchmark_args in parse_benchmark_runs():
        main(benchmark_args)
