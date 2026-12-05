#!/usr/bin/env python3
"""Export frame-matched Bonn RGB-D depth and trajectory ground truth."""

from __future__ import annotations

import argparse
import bisect
import json
import math
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from .prepare_scannet_small_gt import (
        _human_bytes,
        _read_rgb,
        _validate_native_depth,
        _validate_pose,
        discover_selection,
    )
except ImportError:
    from prepare_scannet_small_gt import (
        _human_bytes,
        _read_rgb,
        _validate_native_depth,
        _validate_pose,
        discover_selection,
    )


DEFAULT_MAX_DEPTH_TIME_DELTA = 0.05
DEFAULT_MAX_POSE_BRACKET = 0.10


@dataclass(frozen=True)
class ImageEntry:
    timestamp: float
    timestamp_text: str
    path: Path


@dataclass(frozen=True)
class TrajectoryEntry:
    timestamp: float
    timestamp_text: str
    translation: np.ndarray
    quaternion_xyzw: np.ndarray


@dataclass(frozen=True)
class FrameExport:
    frame_id: int
    prepared_color: Path
    native_color: Path
    native_depth: Path
    pose: np.ndarray
    rgb_timestamp: str
    depth_timestamp: str
    depth_time_delta: float
    pose_timestamp_before: str
    pose_timestamp_after: str
    pose_alpha: float
    depth_size: int


@dataclass(frozen=True)
class SkippedFrame:
    frame_id: int
    rgb_timestamp: str
    reason: str
    nearest_depth_time_delta: float


@dataclass(frozen=True)
class SceneExport:
    name: str
    frames: tuple[FrameExport, ...]
    skipped_frames: tuple[SkippedFrame, ...]

    @property
    def selected_frame_count(self) -> int:
        return len(self.frames) + len(self.skipped_frames)


@dataclass(frozen=True)
class ExportSummary:
    source_root: Path
    selection_root: Path
    output_root: Path
    max_depth_time_delta: float
    max_pose_bracket: float
    scenes: tuple[SceneExport, ...]

    @property
    def frame_count(self) -> int:
        return sum(len(scene.frames) for scene in self.scenes)

    @property
    def selected_frame_count(self) -> int:
        return sum(scene.selected_frame_count for scene in self.scenes)

    @property
    def skipped_frame_count(self) -> int:
        return sum(len(scene.skipped_frames) for scene in self.scenes)

    @property
    def depth_bytes(self) -> int:
        return sum(
            frame.depth_size for scene in self.scenes for frame in scene.frames
        )


def _require_directory(path: Path, description: str) -> Path:
    path = Path(path).expanduser()
    if not path.is_dir():
        raise FileNotFoundError(f"{description} does not exist: {path}")
    return path


def _parse_positive_limit(value: float, description: str) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{description} must be finite and positive, got {value}")
    return value


def _data_lines(path: Path) -> list[tuple[int, list[str]]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise ValueError(f"Could not read native index file {path}") from exc
    return [
        (line_number, line.split())
        for line_number, line in enumerate(lines, start=1)
        if line.strip() and not line.lstrip().startswith("#")
    ]


def _resolve_listed_path(scene_dir: Path, token: str, index_path: Path) -> Path:
    relative = Path(token)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(
            f"Unsafe native path {token!r} listed in {index_path}"
        )
    return scene_dir / relative


def _read_image_index(
    scene_dir: Path,
    filename: str,
    modality: str,
) -> tuple[ImageEntry, ...]:
    index_path = scene_dir / filename
    if not index_path.is_file():
        raise FileNotFoundError(
            f"Native scene {scene_dir.name!r} is missing {modality} index: "
            f"{index_path}"
        )
    entries: list[ImageEntry] = []
    previous_timestamp = -math.inf
    for line_number, fields in _data_lines(index_path):
        if len(fields) != 2:
            raise ValueError(
                f"Malformed {modality} row in {index_path}:{line_number}; "
                f"expected '<timestamp> <path>', got {len(fields)} fields"
            )
        try:
            timestamp = float(fields[0])
        except ValueError as exc:
            raise ValueError(
                f"Invalid {modality} timestamp in {index_path}:{line_number}: "
                f"{fields[0]!r}"
            ) from exc
        if not math.isfinite(timestamp):
            raise ValueError(
                f"Non-finite {modality} timestamp in "
                f"{index_path}:{line_number}"
            )
        if timestamp <= previous_timestamp:
            raise ValueError(
                f"{modality.capitalize()} timestamps must be strictly "
                f"increasing in {index_path}; violation at line {line_number}"
            )
        previous_timestamp = timestamp
        entries.append(
            ImageEntry(
                timestamp=timestamp,
                timestamp_text=fields[0],
                path=_resolve_listed_path(scene_dir, fields[1], index_path),
            )
        )
    if not entries:
        raise ValueError(f"Native {modality} index contains no entries: {index_path}")
    return tuple(entries)


def _read_trajectory(
    scene_dir: Path,
    *,
    duplicate_policy: str = "error",
) -> tuple[TrajectoryEntry, ...]:
    if duplicate_policy not in {"error", "keep_last"}:
        raise ValueError(
            f"Unsupported trajectory duplicate policy: {duplicate_policy!r}"
        )
    trajectory_path = scene_dir / "groundtruth.txt"
    if not trajectory_path.is_file():
        raise FileNotFoundError(
            f"Native scene {scene_dir.name!r} is missing trajectory: "
            f"{trajectory_path}"
        )
    entries: list[TrajectoryEntry] = []
    previous_timestamp = -math.inf
    for line_number, fields in _data_lines(trajectory_path):
        if len(fields) != 8:
            raise ValueError(
                f"Malformed trajectory row in {trajectory_path}:{line_number}; "
                f"expected 8 fields, got {len(fields)}"
            )
        try:
            values = np.asarray([float(value) for value in fields], dtype=np.float64)
        except ValueError as exc:
            raise ValueError(
                f"Invalid numeric trajectory value in "
                f"{trajectory_path}:{line_number}"
            ) from exc
        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite trajectory value in {trajectory_path}:{line_number}"
            )
        timestamp = float(values[0])
        is_duplicate = timestamp == previous_timestamp
        if timestamp < previous_timestamp or (
            is_duplicate and duplicate_policy == "error"
        ):
            raise ValueError(
                f"Trajectory timestamps must be strictly increasing in "
                f"{trajectory_path}; violation at line {line_number}"
            )
        quaternion = values[4:8]
        quaternion_norm = float(np.linalg.norm(quaternion))
        if quaternion_norm <= 1e-12 or not np.isclose(
            quaternion_norm, 1.0, atol=1e-2
        ):
            raise ValueError(
                f"Invalid trajectory quaternion norm {quaternion_norm} in "
                f"{trajectory_path}:{line_number}"
            )
        entry = TrajectoryEntry(
            timestamp=timestamp,
            timestamp_text=fields[0],
            translation=values[1:4],
            quaternion_xyzw=quaternion / quaternion_norm,
        )
        if is_duplicate:
            entries[-1] = entry
        else:
            entries.append(entry)
            previous_timestamp = timestamp
    if len(entries) < 2:
        raise ValueError(
            f"Native trajectory must contain at least two poses: {trajectory_path}"
        )
    return tuple(entries)


def _nearest_image(
    timestamp: float,
    entries: tuple[ImageEntry, ...],
    *,
    max_delta: float,
    scene_name: str,
    frame_id: int,
    allow_too_far: bool = False,
) -> tuple[ImageEntry, float]:
    if not entries:
        raise ValueError(
            f"Native scene {scene_name!r} contains no existing depth images"
        )
    timestamps = [entry.timestamp for entry in entries]
    insertion = bisect.bisect_left(timestamps, timestamp)
    candidates = [
        index
        for index in (insertion - 1, insertion)
        if 0 <= index < len(entries)
    ]
    nearest_index = min(
        candidates,
        key=lambda index: (abs(entries[index].timestamp - timestamp), index),
    )
    nearest = entries[nearest_index]
    delta = abs(nearest.timestamp - timestamp)
    if delta > max_delta + 1e-12 and not allow_too_far:
        raise ValueError(
            f"Native depth timestamp is too far from selection scene "
            f"{scene_name!r}, frame {frame_id}: rgb={timestamp:.9f}, "
            f"depth={nearest.timestamp:.9f}, delta={delta:.6f}s exceeds "
            f"{max_delta:.6f}s"
        )
    return nearest, delta


def _slerp_xyzw(first: np.ndarray, second: np.ndarray, alpha: float) -> np.ndarray:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    dot = float(np.dot(first, second))
    if dot < 0.0:
        second = -second
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        result = first + alpha * (second - first)
        return result / np.linalg.norm(result)
    angle = math.acos(dot)
    denominator = math.sin(angle)
    return (
        math.sin((1.0 - alpha) * angle) / denominator * first
        + math.sin(alpha * angle) / denominator * second
    )


def _quaternion_xyzw_to_rotation(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = quaternion / np.linalg.norm(quaternion)
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _interpolate_pose(
    timestamp: float,
    trajectory: tuple[TrajectoryEntry, ...],
    *,
    max_bracket: float,
    scene_name: str,
    frame_id: int,
) -> tuple[np.ndarray, TrajectoryEntry, TrajectoryEntry, float]:
    timestamps = [entry.timestamp for entry in trajectory]
    insertion = bisect.bisect_left(timestamps, timestamp)
    if insertion < len(trajectory) and math.isclose(
        trajectory[insertion].timestamp,
        timestamp,
        abs_tol=1e-9,
        rel_tol=0.0,
    ):
        before = after = trajectory[insertion]
        alpha = 0.0
    else:
        if insertion == 0 or insertion == len(trajectory):
            raise ValueError(
                f"RGB timestamp lies outside the native trajectory for "
                f"selection scene {scene_name!r}, frame {frame_id}: "
                f"{timestamp:.9f} not in "
                f"[{trajectory[0].timestamp:.9f}, "
                f"{trajectory[-1].timestamp:.9f}]"
            )
        before = trajectory[insertion - 1]
        after = trajectory[insertion]
        bracket = after.timestamp - before.timestamp
        if bracket > max_bracket + 1e-12:
            raise ValueError(
                f"Native trajectory gap is too large for selection scene "
                f"{scene_name!r}, frame {frame_id}: {bracket:.6f}s exceeds "
                f"{max_bracket:.6f}s"
            )
        alpha = (timestamp - before.timestamp) / bracket

    translation = (
        before.translation
        if before is after
        else before.translation + alpha * (after.translation - before.translation)
    )
    quaternion = (
        before.quaternion_xyzw
        if before is after
        else _slerp_xyzw(
            before.quaternion_xyzw, after.quaternion_xyzw, alpha
        )
    )
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = _quaternion_xyzw_to_rotation(quaternion)
    pose[:3, 3] = translation
    validated = _validate_pose(
        pose,
        Path(
            f"{scene_name}/groundtruth.txt at RGB frame "
            f"{frame_id} ({timestamp:.9f})"
        ),
    )
    return validated, before, after, float(alpha)


def _report_progress(
    enabled: bool,
    phase: str,
    scene_index: int,
    scene_count: int,
    scene_name: str,
    completed: int,
    total: int,
) -> None:
    if enabled:
        print(
            f"[{phase} {scene_index}/{scene_count}] {scene_name}: "
            f"{completed}/{total} frames",
            flush=True,
        )


def preflight_export(
    source_root: Path,
    selection_root: Path,
    output_root: Path,
    *,
    max_depth_time_delta: float = DEFAULT_MAX_DEPTH_TIME_DELTA,
    max_pose_bracket: float = DEFAULT_MAX_POSE_BRACKET,
    progress: bool = False,
    progress_every: int = 500,
    skip_missing_depth: bool = False,
) -> ExportSummary:
    """Validate every selected frame and return a complete export description."""
    source_root = _require_directory(source_root, "Native Bonn root")
    selection_root = _require_directory(selection_root, "Selection root")
    output_root = Path(output_root).expanduser()
    max_depth_time_delta = _parse_positive_limit(
        max_depth_time_delta, "Maximum depth timestamp delta"
    )
    max_pose_bracket = _parse_positive_limit(
        max_pose_bracket, "Maximum trajectory bracket"
    )
    if progress_every <= 0:
        raise ValueError(f"progress_every must be positive, got {progress_every}")
    selection = discover_selection(selection_root)

    scenes: list[SceneExport] = []
    scene_count = len(selection)
    for scene_index, (scene_name, selected_frames) in enumerate(
        selection.items(), start=1
    ):
        native_scene = source_root / scene_name
        if not native_scene.is_dir():
            raise FileNotFoundError(
                f"Selection scene {scene_name!r} is missing from native root "
                f"{source_root}"
            )
        rgb_entries = _read_image_index(native_scene, "rgb.txt", "RGB")
        listed_depth_entries = _read_image_index(
            native_scene, "depth.txt", "depth"
        )
        depth_entries = tuple(
            entry for entry in listed_depth_entries if entry.path.is_file()
        )
        if not depth_entries:
            raise FileNotFoundError(
                f"Native scene {scene_name!r} has no depth files listed by "
                f"{native_scene / 'depth.txt'}"
            )
        trajectory = _read_trajectory(native_scene)
        total = len(selected_frames)
        _report_progress(
            progress,
            "preflight",
            scene_index,
            scene_count,
            scene_name,
            0,
            total,
        )

        frames: list[FrameExport] = []
        skipped_frames: list[SkippedFrame] = []
        for completed, (frame_id, prepared_color) in enumerate(
            selected_frames, start=1
        ):
            if frame_id >= len(rgb_entries):
                raise ValueError(
                    f"Selection scene {scene_name!r}, frame {frame_id} cannot "
                    f"index native rgb.txt with {len(rgb_entries)} entries"
                )
            rgb_entry = rgb_entries[frame_id]
            if not rgb_entry.path.is_file():
                raise FileNotFoundError(
                    f"Selection scene {scene_name!r}, frame {frame_id}: native "
                    f"RGB file listed by rgb.txt does not exist: {rgb_entry.path}"
                )

            prepared_rgb = _read_rgb(prepared_color)
            native_rgb = _read_rgb(rgb_entry.path)
            if prepared_rgb.shape != native_rgb.shape or not np.array_equal(
                prepared_rgb, native_rgb
            ):
                mean_error = (
                    float(
                        np.abs(
                            prepared_rgb.astype(np.float32)
                            - native_rgb.astype(np.float32)
                        ).mean()
                    )
                    if prepared_rgb.shape == native_rgb.shape
                    else float("nan")
                )
                raise ValueError(
                    f"RGB mismatch for selection scene {scene_name!r}, frame "
                    f"{frame_id}: prepared_shape={prepared_rgb.shape}, "
                    f"native_shape={native_rgb.shape}, "
                    f"mean_abs_error={mean_error}"
                )

            depth_entry, depth_delta = _nearest_image(
                rgb_entry.timestamp,
                depth_entries,
                max_delta=max_depth_time_delta,
                scene_name=scene_name,
                frame_id=frame_id,
                allow_too_far=skip_missing_depth,
            )
            if depth_delta > max_depth_time_delta + 1e-12:
                skipped_frames.append(
                    SkippedFrame(
                        frame_id=frame_id,
                        rgb_timestamp=rgb_entry.timestamp_text,
                        reason=(
                            "no existing native depth image within the "
                            "timestamp limit"
                        ),
                        nearest_depth_time_delta=depth_delta,
                    )
                )
                if completed % progress_every == 0 or completed == total:
                    _report_progress(
                        progress,
                        "preflight",
                        scene_index,
                        scene_count,
                        scene_name,
                        completed,
                        total,
                    )
                continue
            _validate_native_depth(depth_entry.path, prepared_rgb.shape[:2])
            pose, pose_before, pose_after, pose_alpha = _interpolate_pose(
                rgb_entry.timestamp,
                trajectory,
                max_bracket=max_pose_bracket,
                scene_name=scene_name,
                frame_id=frame_id,
            )
            frames.append(
                FrameExport(
                    frame_id=frame_id,
                    prepared_color=prepared_color,
                    native_color=rgb_entry.path,
                    native_depth=depth_entry.path,
                    pose=pose,
                    rgb_timestamp=rgb_entry.timestamp_text,
                    depth_timestamp=depth_entry.timestamp_text,
                    depth_time_delta=depth_delta,
                    pose_timestamp_before=pose_before.timestamp_text,
                    pose_timestamp_after=pose_after.timestamp_text,
                    pose_alpha=pose_alpha,
                    depth_size=depth_entry.path.stat().st_size,
                )
            )
            if completed % progress_every == 0 or completed == total:
                _report_progress(
                    progress,
                    "preflight",
                    scene_index,
                    scene_count,
                    scene_name,
                    completed,
                    total,
                )
        scenes.append(
            SceneExport(
                name=scene_name,
                frames=tuple(frames),
                skipped_frames=tuple(skipped_frames),
            )
        )

    return ExportSummary(
        source_root=source_root.resolve(),
        selection_root=selection_root.resolve(),
        output_root=output_root.resolve(),
        max_depth_time_delta=max_depth_time_delta,
        max_pose_bracket=max_pose_bracket,
        scenes=tuple(scenes),
    )


def _manifest(summary: ExportSummary) -> dict:
    return {
        "version": 1,
        "dataset": "rgbd_bonn_dataset",
        "source_root": str(summary.source_root),
        "selection_root": str(summary.selection_root),
        "output_root": str(summary.output_root),
        "depth_divisor": 5000.0,
        "pose_convention": "camera_to_world",
        "scene_count": len(summary.scenes),
        "selected_frame_count": summary.selected_frame_count,
        "frame_count": summary.frame_count,
        "skipped_frame_count": summary.skipped_frame_count,
        "depth_bytes": summary.depth_bytes,
        "association": {
            "rgb": "Matthew frame ID is the zero-based row index in rgb.txt",
            "rgb_validation": "decoded pixel equality",
            "depth": "nearest timestamp in depth.txt",
            "max_depth_time_delta_seconds": summary.max_depth_time_delta,
            "pose": (
                "translation interpolation and quaternion SLERP at the RGB "
                "timestamp"
            ),
            "max_pose_bracket_seconds": summary.max_pose_bracket,
        },
        "output_templates": {
            "depth": "<scene>/frame-<frame-id:06d>.depth.png",
            "pose": "<scene>/frame-<frame-id:06d>.pose.txt",
        },
        "scenes": [
            {
                "name": scene.name,
                "selected_frame_count": scene.selected_frame_count,
                "frame_count": len(scene.frames),
                "frames": [
                    {
                        "frame_id": frame.frame_id,
                        "rgb_timestamp": frame.rgb_timestamp,
                        "depth_timestamp": frame.depth_timestamp,
                        "depth_time_delta_seconds": frame.depth_time_delta,
                        "pose_timestamp_before": frame.pose_timestamp_before,
                        "pose_timestamp_after": frame.pose_timestamp_after,
                        "pose_interpolation_alpha": frame.pose_alpha,
                    }
                    for frame in scene.frames
                ],
                "skipped_frames": [
                    {
                        "frame_id": frame.frame_id,
                        "rgb_timestamp": frame.rgb_timestamp,
                        "reason": frame.reason,
                        "nearest_depth_time_delta_seconds": (
                            frame.nearest_depth_time_delta
                        ),
                    }
                    for frame in scene.skipped_frames
                ],
            }
            for scene in summary.scenes
        ],
    }


def write_export(
    summary: ExportSummary,
    *,
    progress: bool = False,
    progress_every: int = 500,
) -> None:
    """Write a fully preflighted export through a temporary sibling directory."""
    output_root = summary.output_root
    if output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    output_root.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(
            prefix=f".{output_root.name}.tmp-",
            dir=output_root.parent,
        )
    )
    try:
        scene_count = len(summary.scenes)
        for scene_index, scene in enumerate(summary.scenes, start=1):
            output_scene = staging / scene.name
            output_scene.mkdir()
            total = len(scene.frames)
            _report_progress(
                progress,
                "write",
                scene_index,
                scene_count,
                scene.name,
                0,
                total,
            )
            for completed, frame in enumerate(scene.frames, start=1):
                output_stem = f"frame-{frame.frame_id:06d}"
                shutil.copy2(
                    frame.native_depth,
                    output_scene / f"{output_stem}.depth.png",
                )
                np.savetxt(
                    output_scene / f"{output_stem}.pose.txt",
                    frame.pose,
                    fmt="%.9f",
                )
                if completed % progress_every == 0 or completed == total:
                    _report_progress(
                        progress,
                        "write",
                        scene_index,
                        scene_count,
                        scene.name,
                        completed,
                        total,
                    )
        (staging / "manifest.json").write_text(
            json.dumps(_manifest(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def prepare_bonn_gt(
    source_root: Path,
    selection_root: Path,
    output_root: Path,
    *,
    dry_run: bool = False,
    max_depth_time_delta: float = DEFAULT_MAX_DEPTH_TIME_DELTA,
    max_pose_bracket: float = DEFAULT_MAX_POSE_BRACKET,
    progress: bool = False,
    progress_every: int = 500,
    skip_missing_depth: bool = False,
) -> ExportSummary:
    output_root = Path(output_root).expanduser()
    if not dry_run and output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    summary = preflight_export(
        source_root,
        selection_root,
        output_root,
        max_depth_time_delta=max_depth_time_delta,
        max_pose_bracket=max_pose_bracket,
        progress=progress,
        progress_every=progress_every,
        skip_missing_depth=skip_missing_depth,
    )
    if not dry_run:
        write_export(
            summary,
            progress=progress,
            progress_every=progress_every,
        )
    return summary


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description=(
            "Export native Bonn sensor depth and absolute camera-to-world GT "
            "for the exact RGB frames in a prepared Matthew input tree."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="native Bonn root containing rgb.txt/depth.txt/groundtruth.txt",
    )
    parser.add_argument(
        "--selection-root",
        type=Path,
        required=True,
        help="prepared root whose flat frame triplets define the selected IDs",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        required=True,
        help="new output root; existing paths are never overwritten",
    )
    parser.add_argument(
        "--max-depth-time-delta",
        type=float,
        default=DEFAULT_MAX_DEPTH_TIME_DELTA,
        help="maximum nearest RGB-to-depth timestamp offset in seconds",
    )
    parser.add_argument(
        "--max-pose-bracket",
        type=float,
        default=DEFAULT_MAX_POSE_BRACKET,
        help="maximum GT trajectory interpolation bracket in seconds",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=500,
        help="report progress after this many frames within each scene",
    )
    parser.add_argument(
        "--skip-missing-depth",
        action="store_true",
        help=(
            "omit selected frames that have no existing native depth image "
            "within --max-depth-time-delta and record them in the manifest"
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="validate and report the complete export without writing files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "dry-run validation" if args.dry_run else "export"
    print(f"Starting Bonn GT {mode}", flush=True)
    print(f"  source:    {args.source_root}", flush=True)
    print(f"  selection: {args.selection_root}", flush=True)
    print(f"  output:    {args.output_root}", flush=True)
    summary = prepare_bonn_gt(
        args.source_root,
        args.selection_root,
        args.output_root,
        dry_run=args.dry_run,
        max_depth_time_delta=args.max_depth_time_delta,
        max_pose_bracket=args.max_pose_bracket,
        progress=True,
        progress_every=args.progress_every,
        skip_missing_depth=args.skip_missing_depth,
    )
    action = "Validated" if args.dry_run else "Exported"
    print(
        f"{action} {summary.frame_count} of {summary.selected_frame_count} "
        f"selected frames across {len(summary.scenes)} "
        f"scenes ({_human_bytes(summary.depth_bytes)} native depth) for "
        f"{summary.output_root}",
        flush=True,
    )
    if summary.skipped_frame_count:
        print(
            f"Skipped {summary.skipped_frame_count} frames without nearby "
            f"native depth; see manifest.json for exact IDs.",
            flush=True,
        )
    for scene in summary.scenes:
        max_delta = max(frame.depth_time_delta for frame in scene.frames)
        print(
            f"  {scene.name}: {len(scene.frames)} frames, "
            f"skipped={len(scene.skipped_frames)}, "
            f"max depth offset={max_delta * 1000.0:.2f} ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
