#!/usr/bin/env python3
"""Export native ScanNet Small GT for frames present in a prepared input tree."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image



SELECTION_SUFFIXES = {
    "color": ".color.png",
    "depth": ".depth.png",
    "pose": ".pose.txt",
}
FRAME_PATTERN = re.compile(r"^frame-(\d+)(?P<suffix>\..+)$")
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


@dataclass(frozen=True)
class FrameExport:
    frame_id: int
    prepared_color: Path
    native_color: Path
    native_depth: Path
    native_camera: Path
    pose: np.ndarray
    depth_size: int


@dataclass(frozen=True)
class SceneExport:
    name: str
    frames: tuple[FrameExport, ...]


@dataclass(frozen=True)
class ExportSummary:
    source_root: Path
    selection_root: Path
    output_root: Path
    scenes: tuple[SceneExport, ...]

    @property
    def frame_count(self) -> int:
        return sum(len(scene.frames) for scene in self.scenes)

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


def _format_ids(frame_ids) -> str:
    ordered = sorted(frame_ids)
    preview = ", ".join(str(frame_id) for frame_id in ordered[:8])
    if len(ordered) > 8:
        preview += ", ..."
    return preview


def _indexed_selection_files(
    scene_dir: Path, suffix: str, modality: str
) -> dict[int, Path]:
    indexed: dict[int, Path] = {}
    for path in sorted(scene_dir.glob(f"*{suffix}")):
        match = FRAME_PATTERN.fullmatch(path.name)
        if match is None or match.group("suffix") != suffix:
            raise ValueError(
                f"Selection scene {scene_dir.name!r} has malformed {modality} "
                f"filename {path.name!r}; expected 'frame-<digits>{suffix}'"
            )
        frame_id = int(match.group(1))
        if frame_id in indexed:
            raise ValueError(
                f"Selection scene {scene_dir.name!r} has duplicate numeric frame "
                f"id {frame_id} in {indexed[frame_id].name!r} and {path.name!r}"
            )
        indexed[frame_id] = path
    return indexed


def discover_selection(selection_root: Path) -> dict[str, list[tuple[int, Path]]]:
    """Return numerically ordered selected frame IDs and prepared RGB paths."""
    selection_root = _require_directory(selection_root, "Selection root")
    scene_dirs = sorted(path for path in selection_root.iterdir() if path.is_dir())
    if not scene_dirs:
        raise ValueError(
            f"Selection root contains no scene directories: {selection_root}"
        )

    selection: dict[str, list[tuple[int, Path]]] = {}
    for scene_dir in scene_dirs:
        by_modality = {
            name: _indexed_selection_files(scene_dir, suffix, name)
            for name, suffix in SELECTION_SUFFIXES.items()
        }
        if not by_modality["color"]:
            raise ValueError(
                f"Selection scene {scene_dir.name!r} contains no "
                f"'frame-*{SELECTION_SUFFIXES['color']}' files"
            )
        color_ids = set(by_modality["color"])
        depth_ids = set(by_modality["depth"])
        pose_ids = set(by_modality["pose"])
        if color_ids != depth_ids or color_ids != pose_ids:
            raise ValueError(
                f"Selection scene {scene_dir.name!r} has unmatched frame "
                f"triplets: missing depth=[{_format_ids(color_ids - depth_ids)}], "
                f"missing pose=[{_format_ids(color_ids - pose_ids)}], "
                f"missing color=[{_format_ids((depth_ids | pose_ids) - color_ids)}]"
            )
        selection[scene_dir.name] = [
            (frame_id, by_modality["color"][frame_id])
            for frame_id in sorted(color_ids)
        ]
    return selection


def _read_rgb(path: Path) -> np.ndarray:
    try:
        with Image.open(path) as image:
            return np.asarray(image.convert("RGB"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode RGB image {path}") from exc


def _png_header(path: Path) -> tuple[int, int, int, int]:
    try:
        with path.open("rb") as handle:
            header = handle.read(26)
    except OSError as exc:
        raise ValueError(f"Could not read depth image {path}") from exc
    if len(header) != 26 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"Native depth is not a valid PNG image: {path}")
    width = int.from_bytes(header[16:20], "big")
    height = int.from_bytes(header[20:24], "big")
    return width, height, header[24], header[25]


def _validate_native_depth(path: Path, rgb_shape: tuple[int, int]) -> None:
    width, height, bit_depth, color_type = _png_header(path)
    if bit_depth != 16 or color_type != 0:
        raise ValueError(
            f"Native depth must be a 16-bit grayscale PNG, got "
            f"bit_depth={bit_depth}, color_type={color_type}: {path}"
        )
    if (height, width) != rgb_shape:
        raise ValueError(
            f"Native RGB/depth shape mismatch: rgb={rgb_shape}, "
            f"depth={(height, width)} for {path}"
        )
    try:
        with Image.open(path) as image:
            depth = np.asarray(image)
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode native depth {path}") from exc
    if depth.ndim != 2 or depth.shape != rgb_shape:
        raise ValueError(
            f"Native depth must decode as one channel with shape {rgb_shape}, "
            f"got {depth.shape}: {path}"
        )


def _validate_pose(pose: np.ndarray, path: Path) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (4, 4):
        raise ValueError(
            f"Native camera pose must have shape (4, 4), got {pose.shape}: {path}"
        )
    if not np.isfinite(pose).all():
        raise ValueError(f"Native camera pose contains non-finite values: {path}")
    if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
        raise ValueError(
            f"Native camera pose has an invalid homogeneous bottom row "
            f"{pose[3].tolist()}: {path}"
        )
    rotation = pose[:3, :3]
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-3):
        raise ValueError(f"Native camera pose rotation is not orthonormal: {path}")
    determinant = float(np.linalg.det(rotation))
    if not np.isclose(determinant, 1.0, atol=1e-3):
        raise ValueError(
            f"Native camera pose rotation determinant must be 1, got "
            f"{determinant}: {path}"
        )
    return pose.astype(np.float32)


def _read_native_pose(path: Path) -> np.ndarray:
    try:
        with np.load(path, allow_pickle=False) as camera:
            if "pose" not in camera.files:
                raise ValueError(f"Native camera archive is missing key 'pose': {path}")
            pose = camera["pose"]
    except ValueError:
        raise
    except (OSError, KeyError) as exc:
        raise ValueError(f"Could not read native camera archive {path}") from exc
    return _validate_pose(pose, path)


def preflight_export(
    source_root: Path,
    selection_root: Path,
    output_root: Path,
) -> ExportSummary:
    """Validate every selected frame and return a complete export description."""
    source_root = _require_directory(source_root, "Native ScanNet Small root")
    selection_root = _require_directory(selection_root, "Selection root")
    output_root = Path(output_root).expanduser()
    selection = discover_selection(selection_root)

    scenes: list[SceneExport] = []
    for scene_name, selected_frames in selection.items():
        native_scene = source_root / scene_name
        if not native_scene.is_dir():
            raise FileNotFoundError(
                f"Selection scene {scene_name!r} is missing from native root "
                f"{source_root}"
            )
        frames: list[FrameExport] = []
        for frame_id, prepared_color in selected_frames:
            native_stem = f"{frame_id:05d}"
            native_color = native_scene / "color" / f"{native_stem}.jpg"
            native_depth = native_scene / "depth" / f"{native_stem}.png"
            native_camera = native_scene / "cam" / f"{native_stem}.npz"
            required = {
                "native RGB": native_color,
                "native depth": native_depth,
                "native camera": native_camera,
            }
            for description, path in required.items():
                if not path.is_file():
                    raise FileNotFoundError(
                        f"Selection scene {scene_name!r}, frame {frame_id}: "
                        f"{description} file does not exist: {path}"
                    )

            prepared_rgb = _read_rgb(prepared_color)
            native_rgb = _read_rgb(native_color)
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
                    f"native_shape={native_rgb.shape}, mean_abs_error={mean_error}"
                )

            _validate_native_depth(native_depth, prepared_rgb.shape[:2])
            pose = _read_native_pose(native_camera)
            frames.append(
                FrameExport(
                    frame_id=frame_id,
                    prepared_color=prepared_color,
                    native_color=native_color,
                    native_depth=native_depth,
                    native_camera=native_camera,
                    pose=pose,
                    depth_size=native_depth.stat().st_size,
                )
            )
        scenes.append(SceneExport(name=scene_name, frames=tuple(frames)))

    return ExportSummary(
        source_root=source_root.resolve(),
        selection_root=selection_root.resolve(),
        output_root=output_root.resolve(),
        scenes=tuple(scenes),
    )


def _manifest(summary: ExportSummary) -> dict:
    return {
        "version": 1,
        "dataset": "scannet_small",
        "source_root": str(summary.source_root),
        "selection_root": str(summary.selection_root),
        "output_root": str(summary.output_root),
        "depth_divisor": 1000.0,
        "pose_convention": "camera_to_world",
        "scene_count": len(summary.scenes),
        "frame_count": summary.frame_count,
        "depth_bytes": summary.depth_bytes,
        "native_templates": {
            "color": "<scene>/color/<frame-id:05d>.jpg",
            "depth": "<scene>/depth/<frame-id:05d>.png",
            "camera": "<scene>/cam/<frame-id:05d>.npz",
        },
        "output_templates": {
            "depth": "<scene>/frame-<frame-id:06d>.depth.png",
            "pose": "<scene>/frame-<frame-id:06d>.pose.txt",
        },
        "scenes": [
            {
                "name": scene.name,
                "frame_count": len(scene.frames),
                "frame_ids": [frame.frame_id for frame in scene.frames],
            }
            for scene in summary.scenes
        ],
    }


def write_export(summary: ExportSummary) -> None:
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
        for scene in summary.scenes:
            output_scene = staging / scene.name
            output_scene.mkdir()
            for frame in scene.frames:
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
        (staging / "manifest.json").write_text(
            json.dumps(_manifest(summary), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(staging, output_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise


def prepare_scannet_small_gt(
    source_root: Path,
    selection_root: Path,
    output_root: Path,
    *,
    dry_run: bool = False,
) -> ExportSummary:
    output_root = Path(output_root).expanduser()
    if not dry_run and output_root.exists():
        raise FileExistsError(f"Output root already exists: {output_root}")
    summary = preflight_export(source_root, selection_root, output_root)
    if not dry_run:
        write_export(summary)
    return summary


def _human_bytes(value: int) -> str:
    size = float(value)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024.0 or unit == "TiB":
            return f"{size:.2f} {unit}"
        size /= 1024.0
    raise AssertionError("unreachable")


def parse_args(argv: Sequence[str] | None = None):
    parser = argparse.ArgumentParser(
        description=(
            "Export native ScanNet Small depth and camera-to-world GT for the "
            "exact frames present in a prepared Matthew input tree."
        )
    )
    parser.add_argument(
        "--source-root",
        type=Path,
        required=True,
        help="native ScanNet Small root containing color/depth/cam scene folders",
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
        "--dry-run",
        action="store_true",
        help="validate and report the complete export without writing files",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    summary = prepare_scannet_small_gt(
        args.source_root,
        args.selection_root,
        args.output_root,
        dry_run=args.dry_run,
    )
    action = "Validated" if args.dry_run else "Exported"
    print(
        f"{action} {summary.frame_count} frames across {len(summary.scenes)} "
        f"scenes ({_human_bytes(summary.depth_bytes)} native depth) for "
        f"{summary.output_root}"
    )
    for scene in summary.scenes:
        print(f"  {scene.name}: {len(scene.frames)} frames")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
