#!/usr/bin/env python3
"""Export cumulative Robust3R point clouds from matched sequence folders."""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np


sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


from eval.benchmark.adapters import (
    bool_tensor_like,
    long_tensor_like,
    move_batch_to_device,
)
from eval.benchmark.multitask_metrics import deterministic_subsample_indices


DEFAULT_CONFIG = Path(__file__).with_name("benchmark.yaml")
DEFAULT_IMAGE_SUFFIX = ".color.png"
DEFAULT_DEPTH_SUFFIX = ".depth.proj.png"
DEFAULT_POSE_SUFFIX = ".pose.txt"

# Depth, pose, and calibration are independently optional inference inputs.
CLEAN_MODALITIES = {
    "rgb_only": (False, False, False),
    "rgb_depth": (True, False, False),
    "rgb_pose": (False, True, False),
    "rgb_intrinsics": (False, False, True),
    "rgb_poseintr": (False, True, True),
    "rgb_depth_pose": (True, True, False),
    "rgb_depth_intrinsics": (True, False, True),
    "rgb_depth_poseintr": (True, True, True),
    "no_rgb_depth": (True, False, False),
    "no_rgb_depth_poseintr": (True, True, True),
}


@dataclass(frozen=True)
class MatchedFrame:
    key: str
    image_path: Path
    depth_path: Path | None = None
    pose_path: Path | None = None


@dataclass(frozen=True)
class FrameCloud:
    points: np.ndarray
    colors: np.ndarray


def _nonempty_suffix(value: str) -> str:
    if not isinstance(value, str) or not value:
        raise argparse.ArgumentTypeError("suffix must be a non-empty string")
    return value


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return parsed


def parse_intrinsics(value: str | Path | Sequence[float]) -> tuple[float, float, float, float]:
    if isinstance(value, Path) or (isinstance(value, str) and "," not in value):
        path = Path(value).expanduser()
        try:
            matrix = np.loadtxt(path, dtype=np.float64)
        except (OSError, ValueError) as exc:
            raise argparse.ArgumentTypeError(
                f"cannot read intrinsics matrix from {path}: {exc}"
            ) from exc
        if matrix.shape != (3, 3) or not np.isfinite(matrix).all():
            raise argparse.ArgumentTypeError("intrinsics file must contain a finite 3x3 matrix")
        values = (matrix[0, 0], matrix[1, 1], matrix[0, 2], matrix[1, 2])
        expected = np.array([
            [values[0], 0.0, values[2]],
            [0.0, values[1], values[3]],
            [0.0, 0.0, 1.0],
        ])
        if not np.allclose(matrix, expected):
            raise argparse.ArgumentTypeError(
                "intrinsics matrix must have zero skew and last row 0,0,1"
            )
        values = tuple(float(part) for part in values)
    elif isinstance(value, str):
        parts = [part.strip() for part in value.split(",")]
        if len(parts) != 4 or any(not part for part in parts):
            raise argparse.ArgumentTypeError(
                "intrinsics must be four comma-separated values: fx,fy,cx,cy"
            )
        try:
            values = tuple(float(part) for part in parts)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                "intrinsics must contain numeric values"
            ) from exc
    else:
        values = tuple(float(part) for part in value)
    if len(values) != 4 or not np.isfinite(values).all():
        raise argparse.ArgumentTypeError("intrinsics must contain four finite values")
    if values[0] <= 0 or values[1] <= 0:
        raise argparse.ArgumentTypeError("fx and fy must be positive")
    return values


def _files_by_key(directory: Path, suffix: str, modality: str) -> dict[str, Path]:
    directory = Path(directory).expanduser()
    if not directory.is_dir():
        raise FileNotFoundError(f"{modality} directory does not exist: {directory}")
    if not suffix:
        raise ValueError(f"{modality} suffix must be non-empty")

    files: dict[str, Path] = {}
    for path in directory.iterdir():
        if not path.is_file() or not path.name.endswith(suffix):
            continue
        key = path.name[: -len(suffix)]
        if not key:
            raise ValueError(
                f"{modality} filename {path.name!r} has an empty frame key"
            )
        files[key] = path
    return files


def discover_matched_frames(
    images_dir: Path,
    depths_dir: Path | None = None,
    poses_dir: Path | None = None,
    *,
    image_suffix: str = DEFAULT_IMAGE_SUFFIX,
    depth_suffix: str = DEFAULT_DEPTH_SUFFIX,
    pose_suffix: str = DEFAULT_POSE_SUFFIX,
) -> list[MatchedFrame]:
    """Match all frames by suffix-stripped key and return lexicographic order."""
    by_modality = {
        "images": _files_by_key(images_dir, image_suffix, "image"),
    }
    if depths_dir is not None:
        by_modality["depths"] = _files_by_key(depths_dir, depth_suffix, "depth")
    if poses_dir is not None:
        by_modality["poses"] = _files_by_key(poses_dir, pose_suffix, "pose")
    all_keys = set().union(*(set(files) for files in by_modality.values()))
    if not all_keys:
        raise ValueError(
            "No input frames found with the configured image, depth, and pose suffixes"
        )

    missing = {
        name: sorted(all_keys - set(files))
        for name, files in by_modality.items()
        if all_keys - set(files)
    }
    if missing:
        details = "; ".join(
            f"missing {name}={keys}" for name, keys in sorted(missing.items())
        )
        raise ValueError(f"Frame-key mismatch across input directories: {details}")

    ordered_keys = sorted(all_keys)
    if len(ordered_keys) < 2:
        raise ValueError("At least two matched frames are required")
    return [
        MatchedFrame(
            key=key,
            image_path=by_modality["images"][key],
            depth_path=by_modality.get("depths", {}).get(key),
            pose_path=by_modality.get("poses", {}).get(key),
        )
        for key in ordered_keys
    ]


def parse_prefix_lengths(value: str | None, num_frames: int) -> list[int]:
    if num_frames < 2:
        raise ValueError("At least two frames are required")
    if value is None or not value.strip():
        return list(range(1, num_frames + 1))
    try:
        prefixes = [int(part.strip()) for part in value.split(",")]
    except ValueError as exc:
        raise ValueError("prefix lengths must be comma-separated integers") from exc
    if any(not part.strip() for part in value.split(",")):
        raise ValueError("prefix lengths cannot contain empty entries")
    if len(prefixes) != len(set(prefixes)):
        raise ValueError("prefix lengths cannot contain duplicates")
    if any(prefix < 1 or prefix > num_frames for prefix in prefixes):
        raise ValueError(
            f"prefix lengths must be within [1, {num_frames}], got {prefixes}"
        )
    return sorted(prefixes)


def read_depth_png(path: Path) -> np.ndarray:
    import cv2

    path = Path(path)
    encoded = np.fromfile(path, dtype=np.uint8)
    depth = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if depth is None:
        raise OSError(f"Could not read depth image: {path}")
    if depth.ndim != 2 or depth.dtype != np.uint16:
        raise ValueError(
            f"Depth image must be a single-channel uint16 PNG, got "
            f"shape={depth.shape}, dtype={depth.dtype}: {path}"
        )
    depth = depth.copy()
    depth[depth == 65535] = 0
    depth = np.nan_to_num(depth.astype(np.float32), nan=0.0) / 1000.0
    depth[(depth > 10.0) | (depth < 1e-3)] = 0.0
    return depth


def read_pose(path: Path) -> np.ndarray:
    path = Path(path)
    pose = np.loadtxt(path, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError(f"Pose must be a 4x4 matrix, got {pose.shape}: {path}")
    if not np.isfinite(pose).all():
        raise ValueError(f"Pose contains non-finite values: {path}")
    return pose


def _read_rgb(path: Path) -> np.ndarray:
    import cv2

    path = Path(path)
    encoded = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Could not read RGB image: {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def _intrinsics_matrix(values: Sequence[float]) -> np.ndarray:
    fx, fy, cx, cy = parse_intrinsics(values)
    return np.array(
        [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def load_sequence_batch(
    frames: Sequence[MatchedFrame],
    *,
    size: int,
    intrinsics: Sequence[float] | None,
    seed: int,
):
    """Load one matched sequence through the benchmark's SevenScenes preprocessing."""
    import cv2
    import torch
    from torch.utils.data._utils.collate import default_collate

    from eval.benchmark.base import BaseStereoViewDataset

    resolution = (512, 384) if size == 512 else 224
    if size not in (224, 512):
        raise ValueError(f"Unsupported image size {size}; expected 224 or 512")

    class MatchedSequenceDataset(BaseStereoViewDataset):
        def __len__(self):
            return 1

        def _get_views(self, idx, target_resolution, rng):
            if idx != 0:
                raise IndexError(idx)
            views = []
            base_intrinsics = _intrinsics_matrix(intrinsics) if intrinsics is not None else None
            for frame in frames:
                image = _read_rgb(frame.image_path)
                if base_intrinsics is None:
                    # Centered placeholder for uncalibrated input preparation;
                    # it is never marked as a supplied calibration prior.
                    height, width = image.shape[:2]
                    camera_intrinsics = _intrinsics_matrix(
                        (max(height, width), max(height, width), width / 2, height / 2)
                    )
                else:
                    camera_intrinsics = base_intrinsics.copy()
                depth = (
                    read_depth_png(frame.depth_path)
                    if frame.depth_path is not None
                    else np.zeros(image.shape[:2], dtype=np.float32)
                )
                if image.shape[:2] != depth.shape:
                    camera_intrinsics[0] *= depth.shape[1] / image.shape[1]
                    camera_intrinsics[1] *= depth.shape[0] / image.shape[0]
                    image = cv2.resize(
                        image,
                        (depth.shape[1], depth.shape[0]),
                        interpolation=cv2.INTER_LINEAR,
                    )
                pose = (
                    read_pose(frame.pose_path)
                    if frame.pose_path is not None
                    else np.eye(4, dtype=np.float32)
                )
                image, depth, camera_intrinsics = self._crop_resize_if_necessary(
                    image,
                    depth,
                    camera_intrinsics,
                    target_resolution,
                    rng=rng,
                    info=str(frame.image_path),
                )
                views.append(
                    {
                        "img": image,
                        "depthmap": depth,
                        "camera_pose": pose,
                        "camera_intrinsics": camera_intrinsics.astype(np.float32),
                        "dataset": "matched_sequence",
                        "label": frame.key,
                        "instance": str(frame.image_path),
                    }
                )
            return views

    dataset = MatchedSequenceDataset(
        split="test",
        resolution=resolution,
        seed=None,
        frame_cutoff=len(frames),
        seq_length=len(frames),
    )
    dataset._rng = np.random.default_rng(seed=int(seed))
    views = dataset[0]
    return default_collate([views])


def prepare_model_fields(batch: Sequence[dict]) -> None:
    """Add the explicit presence/state fields expected by Blind3r."""
    import torch

    for view in batch:
        batch_size = int(view["img"].shape[0])
        scalar_ref = view["img_mask"].to(dtype=torch.bool).view(batch_size)
        view["img_mask"] = scalar_ref
        view["ray_mask"] = view["ray_mask"].to(dtype=torch.bool).view(batch_size)
        for key in ("pose_present", "intrinsics_present", "depth_present"):
            view[key] = bool_tensor_like(True, scalar_ref)
        view["is_metric"] = bool_tensor_like(True, scalar_ref)
        view["is_metric_scale"] = view["is_metric"].clone()
        for key in ("camera_only", "depth_only", "single_view"):
            view[key] = bool_tensor_like(False, scalar_ref)
        view["sky_mask"] = torch.zeros_like(view["valid_mask"], dtype=torch.bool)
        view["pose_prior_case"] = long_tensor_like(1, scalar_ref)
        view["intrinsics_prior_case"] = long_tensor_like(1, scalar_ref)
        view["depth_prior_case"] = long_tensor_like(1, scalar_ref)


def apply_input_scenario(batch: Sequence[dict], scenario: str, seed: int) -> None:
    from eval.benchmark.blind3r_prior_scenarios import PRIOR_CASE_ABSENT, apply_scenario

    if scenario not in ("rgb_depth_pose", "rgb_depth_intrinsics"):
        apply_scenario(batch, scenario, seed=seed)
        return
    apply_scenario(batch, "rgb_depth_poseintr", seed=seed)
    absent = "intrinsics" if scenario == "rgb_depth_pose" else "pose"
    for view in batch:
        reference = view[f"{absent}_present"]
        view[f"{absent}_present"] = bool_tensor_like(False, reference)
        view[f"{absent}_prior_case"] = long_tensor_like(PRIOR_CASE_ABSENT, reference)


def normalized_rgb_from_batch(batch: Sequence[Mapping[str, object]]) -> list[np.ndarray]:
    colors = []
    for view in batch:
        image = view["img"]
        if hasattr(image, "detach"):
            image = image[0].detach().cpu().permute(1, 2, 0).numpy()
        else:
            image = np.asarray(image)[0].transpose(1, 2, 0)
        colors.append(np.clip((image + 1.0) * 0.5, 0.0, 1.0).astype(np.float32))
    return colors


def _as_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        import torch

        value = value.detach().cpu()
        if value.dtype == torch.bfloat16:
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


def export_predictions(
    predictions: Sequence[Mapping[str, object]],
    frames: Sequence[MatchedFrame],
    output_dir: Path,
) -> list[dict[str, object]]:
    """Save unfiltered camera-space depth, self-view confidence, and c2w poses."""
    import torch
    from dust3r.utils.camera import pose_encoding_to_camera

    if len(predictions) != len(frames):
        raise ValueError("Prediction/frame count mismatch")
    destination = Path(output_dir) / "predictions"
    destination.mkdir(parents=True, exist_ok=True)
    outputs = []
    for index, (prediction, frame) in enumerate(zip(predictions, frames)):
        points = _as_numpy(prediction["pts3d_in_self_view"])
        if points.ndim != 4 or points.shape[0] != 1 or points.shape[-1] != 3:
            raise ValueError("Prediction export requires BxHxWx3 points with batch size one")
        depth = points[0, ..., 2].astype(np.float32)
        confidence_key = "conf_self" if "conf_self" in prediction else "conf"
        confidence = _as_numpy(prediction[confidence_key])
        if confidence.shape != (1, *depth.shape):
            raise ValueError(f"Prediction confidence shape mismatch at frame {index}")
        confidence = confidence[0].astype(np.float32)
        pose = prediction["camera_pose"]
        if pose.shape[-2:] != (4, 4):
            pose = pose_encoding_to_camera(torch.as_tensor(pose))
        pose = _as_numpy(pose).astype(np.float32)
        if pose.shape != (1, 4, 4):
            raise ValueError("Prediction export requires one 4x4 camera-to-world pose")
        if not all(np.isfinite(value).all() for value in (depth, confidence, pose)):
            raise ValueError(f"Non-finite prediction at frame {index}")
        path = destination / f"frame{index:06d}.npz"
        np.savez_compressed(
            path, depth=depth, confidence=confidence,
            camera_to_world=pose[0], frame_key=np.asarray(frame.key),
        )
        outputs.append({"frame_key": frame.key, "path": str(path)})
    return outputs


def extract_frame_clouds(
    predictions: Sequence[Mapping[str, object]],
    colors: Sequence[np.ndarray],
    *,
    confidence_threshold: float | None = None,
    max_points_per_frame: int | None = None,
) -> list[FrameCloud]:
    if len(predictions) != len(colors):
        raise ValueError(
            f"Prediction/color length mismatch: {len(predictions)} != {len(colors)}"
        )
    clouds = []
    for frame_index, (prediction, rgb) in enumerate(zip(predictions, colors)):
        if "pts3d_in_other_view" not in prediction:
            raise KeyError(
                f"Prediction {frame_index} is missing 'pts3d_in_other_view'"
            )
        points = _as_numpy(prediction["pts3d_in_other_view"])
        if points.ndim == 4:
            if points.shape[0] != 1:
                raise ValueError("Prefix export requires batch size one")
            points = points[0]
        rgb = np.asarray(rgb)
        if points.shape != (*rgb.shape[:2], 3):
            raise ValueError(
                f"Point/color shape mismatch at frame {frame_index}: "
                f"points={points.shape}, colors={rgb.shape}"
            )
        valid = np.isfinite(points).all(axis=-1)
        valid &= np.linalg.norm(points, axis=-1) > 1e-6
        if confidence_threshold is not None:
            if "conf" not in prediction:
                raise KeyError(
                    f"Prediction {frame_index} has no 'conf' for confidence filtering"
                )
            confidence = _as_numpy(prediction["conf"])
            if confidence.ndim == 3:
                if confidence.shape[0] != 1:
                    raise ValueError("Prefix export requires batch size one")
                confidence = confidence[0]
            if confidence.shape != valid.shape:
                raise ValueError(
                    f"Confidence shape mismatch at frame {frame_index}: "
                    f"{confidence.shape} != {valid.shape}"
                )
            valid &= np.isfinite(confidence)
            valid &= confidence > float(confidence_threshold)

        frame_points = points[valid].reshape(-1, 3)
        frame_colors = rgb[valid].reshape(-1, 3)
        if max_points_per_frame is not None:
            indices = deterministic_subsample_indices(
                len(frame_points), int(max_points_per_frame)
            )
            frame_points = frame_points[indices]
            frame_colors = frame_colors[indices]
        clouds.append(
            FrameCloud(
                points=frame_points.astype(np.float32, copy=False),
                colors=frame_colors.astype(np.float32, copy=False),
            )
        )
    return clouds


def cumulative_cloud(
    frame_clouds: Sequence[FrameCloud], prefix_length: int
) -> FrameCloud:
    if prefix_length < 1 or prefix_length > len(frame_clouds):
        raise ValueError(
            f"prefix_length must be in [1, {len(frame_clouds)}], got {prefix_length}"
        )
    selected = frame_clouds[:prefix_length]
    points = np.concatenate([cloud.points for cloud in selected], axis=0)
    colors = np.concatenate([cloud.colors for cloud in selected], axis=0)
    if len(points) == 0:
        raise ValueError(f"Prefix {prefix_length} contains no valid points")
    return FrameCloud(points=points, colors=colors)


def _safe_filename_component(value: str) -> str:
    safe = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in value
    ).strip("._-")
    return safe or "frame"


def write_binary_ply(path: Path, cloud: FrameCloud) -> None:
    import open3d as o3d

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(cloud.points)
    point_cloud.colors = o3d.utility.Vector3dVector(
        np.clip(cloud.colors, 0.0, 1.0)
    )
    succeeded = o3d.io.write_point_cloud(
        str(path),
        point_cloud,
        write_ascii=False,
        compressed=False,
        print_progress=False,
    )
    if not succeeded:
        raise OSError(f"Open3D failed to write point cloud: {path}")


def export_prefix_clouds(
    frame_clouds: Sequence[FrameCloud],
    frames: Sequence[MatchedFrame],
    prefix_lengths: Sequence[int],
    output_dir: Path,
    *,
    writer=write_binary_ply,
) -> list[dict[str, object]]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for prefix_length in prefix_lengths:
        cloud = cumulative_cloud(frame_clouds, int(prefix_length))
        final_key = frames[prefix_length - 1].key
        filename = (
            f"map_prefix_{prefix_length:04d}_through_"
            f"{_safe_filename_component(final_key)}.ply"
        )
        path = output_dir / filename
        writer(path, cloud)
        outputs.append(
            {
                "prefix_length": int(prefix_length),
                "final_frame_key": final_key,
                "point_count": int(len(cloud.points)),
                "path": str(path),
            }
        )
    return outputs


def _effective_defaults(config_path: Path, environment=None) -> dict[str, object]:
    from eval.benchmark.dataset_registry import (
        load_benchmark_config,
        resolve_run_settings,
    )

    config = load_benchmark_config(config_path)
    return resolve_run_settings(
        config,
        environment=os.environ if environment is None else environment,
        overrides={"num_views": 2, "seq_length": 2},
    )


def parse_args(argv=None, environment=None):
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    selected, _ = preliminary.parse_known_args(raw_argv)
    defaults = _effective_defaults(selected.config, environment=environment)

    parser = argparse.ArgumentParser(
        description="Run Robust3R on images with independently optional depth, pose, and calibration priors"
    )
    parser.add_argument("--config", type=Path, default=selected.config)
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--depths-dir", type=Path, help="optional depth priors")
    parser.add_argument("--poses-dir", type=Path, help="optional camera-to-world pose priors")
    parser.add_argument(
        "--image-suffix", type=_nonempty_suffix, default=DEFAULT_IMAGE_SUFFIX
    )
    parser.add_argument(
        "--depth-suffix", type=_nonempty_suffix, default=DEFAULT_DEPTH_SUFFIX
    )
    parser.add_argument(
        "--pose-suffix", type=_nonempty_suffix, default=DEFAULT_POSE_SUFFIX
    )
    parser.add_argument(
        "--scenario", default="auto",
        help="auto selects supplied modalities; otherwise use a clean modality or benchmark scenario",
    )
    parser.add_argument(
        "--prefix-lengths",
        default=None,
        help="comma-separated cumulative frame counts; defaults to every count from 1",
    )
    parser.add_argument(
        "--intrinsics",
        type=parse_intrinsics,
        default=None,
        help="optional fx,fy,cx,cy or path to a shared 3x3 intrinsics text matrix before crop/resize",
    )
    parser.add_argument(
        "--confidence-threshold",
        type=float,
        default=None,
        help="optional strict lower bound on predicted confidence",
    )
    parser.add_argument(
        "--max-points-per-frame",
        type=_positive_int,
        default=None,
        help="optional deterministic per-frame export cap",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--save-predictions", action="store_true",
        help="also save per-frame depth, confidence, and camera-to-world poses as NPZ",
    )
    parser.add_argument(
        "--checkpoint",
        "--weights",
        dest="checkpoint",
        default=defaults["checkpoint"],
    )
    parser.add_argument("--model-name", default=defaults["model_name"])
    parser.add_argument(
        "--model-update-type",
        choices=("cut3r", "ttt3r", "state_afg_img_ttt3r", "state_afg_pose_ttt3r"),
        default=defaults["model_update_type"],
    )
    parser.add_argument("--afg-tau", type=float, default=defaults["afg_tau"])
    parser.add_argument(
        "--afg-pose-tau", type=float, default=defaults["afg_pose_tau"]
    )
    parser.add_argument("--size", type=int, choices=(224, 512), default=defaults["size"])
    parser.add_argument(
        "--precision",
        choices=("fp32", "tf32", "bf16", "fp16"),
        default=None,
        help="defaults to the config precision on CUDA and to fp32 on CPU",
    )
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(raw_argv)
    if args.scenario == "auto":
        supplied = (
            args.depths_dir is not None,
            args.poses_dir is not None,
            args.intrinsics is not None,
        )
        args.scenario = next(
            name for name, modalities in CLEAN_MODALITIES.items()
            if name.startswith("rgb_") and modalities == supplied
        )
    if args.scenario in CLEAN_MODALITIES:
        required = CLEAN_MODALITIES[args.scenario]
        for needed, value, flag in zip(
            required,
            (args.depths_dir, args.poses_dir, args.intrinsics),
            ("--depths-dir", "--poses-dir", "--intrinsics"),
        ):
            if needed and value is None:
                parser.error(f"{flag} is required for --scenario {args.scenario}")
    elif args.depths_dir is None or args.poses_dir is None or args.intrinsics is None:
        parser.error("Benchmark corruption/recovery scenarios require --depths-dir, --poses-dir, and --intrinsics")
    if args.precision is None:
        if not str(args.device).startswith("cuda"):
            args.precision = "fp32"
        elif defaults["precision"] is not None:
            args.precision = defaults["precision"]
        else:
            args.precision = "fp16" if defaults.get("amp") else "fp32"
    if args.confidence_threshold is not None and not np.isfinite(
        args.confidence_threshold
    ):
        parser.error("--confidence-threshold must be finite")
    return args


def _metadata(
    args,
    frames: Sequence[MatchedFrame],
    prefix_lengths: Sequence[int],
    outputs: Sequence[Mapping[str, object]],
    model_settings: Mapping[str, object],
    prediction_outputs: Sequence[Mapping[str, object]] = (),
) -> dict[str, object]:
    from eval.benchmark.benchmark_io import git_revision, sha256_file

    revision, dirty = git_revision(Path(__file__).resolve().parents[2])
    return {
        "format_version": 1,
        "coordinate_frame": "raw_predicted_global",
        "config": str(Path(args.config).resolve()),
        "checkpoint": str(args.checkpoint),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "git_commit": revision,
        "git_dirty": dirty,
        "model_name": args.model_name,
        "model_settings": dict(model_settings),
        "precision": args.precision,
        "size": int(args.size),
        "scenario": args.scenario,
        "seed": int(args.seed),
        "input": {
            "images_dir": str(Path(args.images_dir).resolve()),
            "depths_dir": str(args.depths_dir.resolve()) if args.depths_dir is not None else None,
            "poses_dir": str(args.poses_dir.resolve()) if args.poses_dir is not None else None,
            "image_suffix": args.image_suffix,
            "depth_suffix": args.depth_suffix,
            "pose_suffix": args.pose_suffix,
            "intrinsics": list(args.intrinsics) if args.intrinsics is not None else None,
            "intrinsics_source": "provided" if args.intrinsics is not None else "centered_placeholder",
            "frame_keys": [frame.key for frame in frames],
            "matched_files": [
                {
                    "key": frame.key,
                    "image": str(frame.image_path.resolve()),
                    "depth": str(frame.depth_path.resolve()) if frame.depth_path is not None else None,
                    "pose": str(frame.pose_path.resolve()) if frame.pose_path is not None else None,
                }
                for frame in frames
            ],
        },
        "export": {
            "prefix_lengths": list(prefix_lengths),
            "confidence_threshold": args.confidence_threshold,
            "max_points_per_frame": args.max_points_per_frame,
            "color_source": "original_dataset_rgb",
            "outputs": list(outputs),
            "prediction_outputs": list(prediction_outputs),
            "prediction_format": {
                "depth": "HxW float32 camera-space Z, at processed image resolution",
                "confidence": "HxW float32 self-view confidence; falls back to cross-view confidence",
                "camera_to_world": "4x4 float32 pose in the raw predicted global frame",
                "camera_axes": "OpenCV: X right, Y down, Z forward",
                "frame_key": "source filename stem, stored as a Unicode scalar",
            } if prediction_outputs else None,
        },
    }


def main(argv=None) -> int:
    args = parse_args(argv)
    frames = discover_matched_frames(
        args.images_dir,
        args.depths_dir,
        args.poses_dir,
        image_suffix=args.image_suffix,
        depth_suffix=args.depth_suffix,
        pose_suffix=args.pose_suffix,
    )
    prefix_lengths = parse_prefix_lengths(args.prefix_lengths, len(frames))

    import torch

    from dust3r.inference import inference_precision_context
    from eval.benchmark.adapters import create_adapter
    from eval.benchmark.blind3r_prior_scenarios import SCENARIO_APPLIERS

    if args.scenario not in SCENARIO_APPLIERS and args.scenario not in CLEAN_MODALITIES:
        raise ValueError(
            f"--scenario must name one concrete scenario, got {args.scenario!r}"
        )
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    if device.type != "cuda" and args.precision != "fp32":
        raise ValueError("CPU prefix export supports only fp32 precision")

    batch = load_sequence_batch(
        frames,
        size=args.size,
        intrinsics=args.intrinsics,
        seed=args.seed,
    )
    original_colors = normalized_rgb_from_batch(batch)
    prepare_model_fields(batch)
    move_batch_to_device(batch, device)
    apply_input_scenario(batch, args.scenario, seed=args.seed)

    adapter = create_adapter(
        args.model_name,
        args.checkpoint,
        device,
        model_update_type=args.model_update_type,
        afg_tau=args.afg_tau,
        afg_pose_tau=args.afg_pose_tau,
    )
    with torch.inference_mode(), inference_precision_context(args.precision, device):
        output = adapter.predict(batch)

    frame_clouds = extract_frame_clouds(
        output.predictions,
        original_colors,
        confidence_threshold=args.confidence_threshold,
        max_points_per_frame=args.max_points_per_frame,
    )
    model_settings = adapter.model_settings()
    prediction_outputs = (
        export_predictions(output.predictions, frames, args.output_dir)
        if args.save_predictions else []
    )
    del output, batch, adapter
    if device.type == "cuda":
        torch.cuda.empty_cache()
    outputs = export_prefix_clouds(
        frame_clouds,
        frames,
        prefix_lengths,
        args.output_dir,
    )
    metadata = _metadata(
        args,
        frames,
        prefix_lengths,
        outputs,
        model_settings,
        prediction_outputs,
    )
    metadata_path = Path(args.output_dir) / "metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Matched {len(frames)} frames")
    print(f"Scenario: {args.scenario}")
    for output_info in outputs:
        print(
            f"Wrote {output_info['path']} "
            f"({output_info['point_count']} points)"
        )
    print(f"Wrote {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
