#!/usr/bin/env python3
"""Export native TUM RGB-D GT for frames present in a prepared input tree."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

try:
    from .prepare_bonn_gt import (
        _human_bytes,
        _interpolate_pose,
        _nearest_image,
        _parse_positive_limit,
        _read_image_index,
        _read_rgb,
        _read_trajectory,
        _report_progress,
        _require_directory,
        _validate_native_depth,
        discover_selection,
    )
except ImportError:
    from prepare_bonn_gt import (
        _human_bytes,
        _interpolate_pose,
        _nearest_image,
        _parse_positive_limit,
        _read_image_index,
        _read_rgb,
        _read_trajectory,
        _report_progress,
        _require_directory,
        _validate_native_depth,
        discover_selection,
    )


DEFAULT_MAX_DEPTH_TIME_DELTA = 0.05
DEFAULT_MAX_POSE_BRACKET = 0.05


@dataclass(frozen=True)
class FrameExport:
    frame_id: int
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
    trajectory_time_delta: float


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


def _rgb_mismatch_message(
    scene_name: str,
    frame_id: int,
    prepared_rgb: np.ndarray,
    native_rgb: np.ndarray,
) -> str:
    mean_error = (
        float(
            np.abs(
                prepared_rgb.astype(np.float32) - native_rgb.astype(np.float32)
            ).mean()
        )
        if prepared_rgb.shape == native_rgb.shape
        else float("nan")
    )
    return (
        f"RGB mismatch for selection scene {scene_name!r}, frame {frame_id}: "
        f"prepared_shape={prepared_rgb.shape}, native_shape={native_rgb.shape}, "
        f"mean_abs_error={mean_error}"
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
) -> ExportSummary:
    """Validate the complete TUM selection before any output is created."""
    source_root = _require_directory(source_root, "Native TUM root")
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
        depth_entries = _read_image_index(native_scene, "depth.txt", "depth")
        missing_depths = [
            entry.path for entry in depth_entries if not entry.path.is_file()
        ]
        if missing_depths:
            preview = ", ".join(str(path) for path in missing_depths[:3])
            if len(missing_depths) > 3:
                preview += ", ..."
            raise FileNotFoundError(
                f"Native scene {scene_name!r} has {len(missing_depths)} depth "
                f"files listed by depth.txt that do not exist: {preview}"
            )
        trajectory = _read_trajectory(
            native_scene,
            duplicate_policy="keep_last",
        )
        trajectory_start = trajectory[0].timestamp
        trajectory_end = trajectory[-1].timestamp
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
                raise ValueError(
                    _rgb_mismatch_message(
                        scene_name,
                        frame_id,
                        prepared_rgb,
                        native_rgb,
                    )
                )

            depth_entry, depth_delta = _nearest_image(
                rgb_entry.timestamp,
                depth_entries,
                max_delta=max_depth_time_delta,
                scene_name=scene_name,
                frame_id=frame_id,
            )
            _validate_native_depth(depth_entry.path, prepared_rgb.shape[:2])

            if not trajectory_start <= rgb_entry.timestamp <= trajectory_end:
                trajectory_delta = min(
                    abs(rgb_entry.timestamp - trajectory_start),
                    abs(rgb_entry.timestamp - trajectory_end),
                )
                skipped_frames.append(
                    SkippedFrame(
                        frame_id=frame_id,
                        rgb_timestamp=rgb_entry.timestamp_text,
                        reason="RGB timestamp lies outside the native trajectory",
                        trajectory_time_delta=trajectory_delta,
                    )
                )
            else:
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
        "dataset": "tum",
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
            "outside_trajectory": "skip frame",
            "duplicate_trajectory_timestamps": "keep last row",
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
                "skipped_frame_count": len(scene.skipped_frames),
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
                        "trajectory_time_delta_seconds": (
                            frame.trajectory_time_delta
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
    """Write a preflighted export through a temporary sibling directory."""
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


def prepare_tum_gt(
    source_root: Path,
    selection_root: Path,
    output_root: Path,
    *,
    dry_run: bool = False,
    max_depth_time_delta: float = DEFAULT_MAX_DEPTH_TIME_DELTA,
    max_pose_bracket: float = DEFAULT_MAX_POSE_BRACKET,
    progress: bool = False,
    progress_every: int = 500,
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
            "Export native TUM sensor depth and absolute camera-to-world GT "
            "for the RGB frames in a prepared Matthew input tree."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="native TUM root containing rgb.txt/depth.txt/groundtruth.txt",
    )
    parser.add_argument(
        "--selection-root",
        type=Path,
        required=True,
        help="prepared root whose flat frame triplets define selected IDs",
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
        "--dry-run",
        action="store_true",
        help="validate and report the complete export without writing files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    mode = "dry-run validation" if args.dry_run else "export"
    print(f"Starting TUM GT {mode}", flush=True)
    print(f"  source:    {args.source_root}", flush=True)
    print(f"  selection: {args.selection_root}", flush=True)
    print(f"  output:    {args.output_root}", flush=True)
    summary = prepare_tum_gt(
        args.source_root,
        args.selection_root,
        args.output_root,
        dry_run=args.dry_run,
        max_depth_time_delta=args.max_depth_time_delta,
        max_pose_bracket=args.max_pose_bracket,
        progress=True,
        progress_every=args.progress_every,
    )
    action = "Validated" if args.dry_run else "Exported"
    print(
        f"{action} {summary.frame_count} of {summary.selected_frame_count} "
        f"selected frames across {len(summary.scenes)} scenes "
        f"({_human_bytes(summary.depth_bytes)} native depth) for "
        f"{summary.output_root}",
        flush=True,
    )
    if summary.skipped_frame_count:
        print(
            f"Skipped {summary.skipped_frame_count} frames outside native "
            f"trajectory coverage; see manifest.json for exact IDs.",
            flush=True,
        )
    for scene in summary.scenes:
        max_delta = max(
            (frame.depth_time_delta for frame in scene.frames),
            default=0.0,
        )
        print(
            f"  {scene.name}: {len(scene.frames)} frames, "
            f"skipped={len(scene.skipped_frames)}, "
            f"max depth offset={max_delta * 1000.0:.2f} ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
