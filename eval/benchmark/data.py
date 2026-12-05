import os
import cv2
import json
import numpy as np
import os.path as osp
import re
from pathlib import Path
from collections import deque
import random
from eval.benchmark.base import BaseStereoViewDataset
from eval.benchmark.frame_selection import select_frame_positions, select_frames
from eval.benchmark.kitti_odometry import (
    camera2_parameters,
    load_poses,
    project_velodyne_to_depth,
    read_calibration,
    resolve_velodyne_to_camera0,
)


def imread_cv2(path, options=cv2.IMREAD_COLOR):
    """Read an image with Unicode-path support and RGB channel order."""
    if isinstance(path, str):
        path = Path(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), options)
    if image is None:
        raise OSError(f"Could not read image {path}")
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image
import eval.benchmark.dataset_utils.cropping as cropping
from PIL import Image
from scipy.spatial.transform import Rotation as R

def shuffle_deque(dq, seq_length=None, seed=None):
    # Set the random seed for reproducibility
    if seed is not None:
        random.seed(seed)

    # Convert deque to list, shuffle, and convert back
    shuffled_list = list(dq)
    random.shuffle(shuffled_list)
    if seq_length is not None:
        shuffled_list = shuffled_list[:seq_length]
    return deque(shuffled_list)

def _validate_exclude_scenes(value, dataset_name):
    if value is None:
        return frozenset()
    if not isinstance(value, (list, tuple)):
        raise ValueError(
            f"{dataset_name} exclude_scenes must be a list of scene names"
        )
    names = []
    for scene_name in value:
        if not isinstance(scene_name, str) or not scene_name.strip():
            raise ValueError(
                f"{dataset_name} exclude_scenes entries must be non-empty strings"
            )
        names.append(scene_name.strip())
    if len(names) != len(set(names)):
        raise ValueError(
            f"{dataset_name} exclude_scenes cannot contain duplicate scene names"
        )
    return frozenset(names)


def _is_excluded_scene(scene_id, exclude_scenes, *, include_parent=False):
    normalized = str(scene_id).replace("\\", "/").strip("/")
    if normalized in exclude_scenes:
        return True
    return include_parent and normalized.split("/", 1)[0] in exclude_scenes


class FlatRGBDPose(BaseStereoViewDataset):
    """RGB-D sequences stored as matched flat frame triplets.

    Each immediate child directory of ``ROOT`` is one sequence and contains
    files such as ``frame-000123.color.png``, ``frame-000123.depth.png``, and
    ``frame-000123.pose.txt``. Frame identifiers are discovered from filenames
    rather than synthesized, so gaps in the original sequence are preserved.
    """

    SUPPORTED_POSE_CONVENTIONS = ("camera_to_world", "world_to_camera")

    def __init__(
        self,
        *,
        ROOT,
        root_gt=None,
        dataset_name,
        intrinsics,
        depth_divisor=1000.0,
        depth_divisor_gt=None,
        pose_convention="camera_to_world",
        pose_convention_gt="camera_to_world",
        exclude_scenes=None,
        color_suffix=".color.png",
        depth_suffix=".depth.png",
        pose_suffix=".pose.txt",
        **kwargs,
    ):
        self.ROOT = Path(ROOT)
        self.ROOT_GT = None if root_gt is None else Path(root_gt)
        self.dataset_name = str(dataset_name).strip()
        if not self.dataset_name:
            raise ValueError("FlatRGBDPose dataset_name must be a non-empty string")

        calibration = np.asarray(intrinsics, dtype=np.float32)
        if calibration.shape != (4,) or not np.isfinite(calibration).all():
            raise ValueError(
                "FlatRGBDPose intrinsics must be finite [fx, fy, cx, cy], "
                f"got {intrinsics!r}"
            )
        fx, fy, cx, cy = calibration.tolist()
        if fx <= 0 or fy <= 0:
            raise ValueError(
                f"FlatRGBDPose focal lengths must be positive, got fx={fx}, fy={fy}"
            )
        self.intrinsics = np.array(
            [[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )

        self.depth_divisor = float(depth_divisor)
        if not np.isfinite(self.depth_divisor) or self.depth_divisor <= 0:
            raise ValueError(
                "FlatRGBDPose depth_divisor must be finite and positive, "
                f"got {depth_divisor!r}"
            )
        if pose_convention not in self.SUPPORTED_POSE_CONVENTIONS:
            raise ValueError(
                "FlatRGBDPose pose_convention must be one of "
                f"{self.SUPPORTED_POSE_CONVENTIONS}, got {pose_convention!r}"
            )
        self.pose_convention = pose_convention
        if depth_divisor_gt is None:
            depth_divisor_gt = self.depth_divisor
        self.depth_divisor_gt = float(depth_divisor_gt)
        if (
            not np.isfinite(self.depth_divisor_gt)
            or self.depth_divisor_gt <= 0
        ):
            raise ValueError(
                "FlatRGBDPose depth_divisor_gt must be finite and positive, "
                f"got {depth_divisor_gt!r}"
            )
        if pose_convention_gt not in self.SUPPORTED_POSE_CONVENTIONS:
            raise ValueError(
                "FlatRGBDPose pose_convention_gt must be one of "
                f"{self.SUPPORTED_POSE_CONVENTIONS}, "
                f"got {pose_convention_gt!r}"
            )
        self.pose_convention_gt = pose_convention_gt
        self.exclude_scenes = self._validate_exclude_scenes(exclude_scenes)

        self.color_suffix = self._validate_suffix(color_suffix, "color_suffix")
        self.depth_suffix = self._validate_suffix(depth_suffix, "depth_suffix")
        self.pose_suffix = self._validate_suffix(pose_suffix, "pose_suffix")
        suffixes = (self.color_suffix, self.depth_suffix, self.pose_suffix)
        if len(set(suffixes)) != len(suffixes):
            raise ValueError(f"FlatRGBDPose suffixes must be distinct, got {suffixes}")

        super().__init__(**kwargs)
        self.scenes = self._discover_scenes()

    @staticmethod
    def _validate_suffix(value, name):
        if not isinstance(value, str) or not value:
            raise ValueError(f"FlatRGBDPose {name} must be a non-empty string")
        return value

    @staticmethod
    def _validate_exclude_scenes(value):
        return _validate_exclude_scenes(value, "FlatRGBDPose")

    @staticmethod
    def _format_ids(frame_ids):
        preview = ", ".join(str(frame_id) for frame_id in sorted(frame_ids)[:8])
        if len(frame_ids) > 8:
            preview += ", ..."
        return preview

    def _indexed_files(self, scene_dir, suffix, modality):
        pattern = re.compile(rf"^frame-(\d+){re.escape(suffix)}$")
        indexed = {}
        for path in sorted(scene_dir.glob(f"*{suffix}")):
            match = pattern.fullmatch(path.name)
            if match is None:
                raise ValueError(
                    f"FlatRGBDPose scene {scene_dir.name!r} has malformed "
                    f"{modality} filename {path.name!r}; expected "
                    f"'frame-<digits>{suffix}'"
                )
            numeric_id = int(match.group(1))
            if numeric_id in indexed:
                other = indexed[numeric_id]
                raise ValueError(
                    f"FlatRGBDPose scene {scene_dir.name!r} has duplicate numeric "
                    f"frame id {numeric_id} in {other.name!r} and {path.name!r}"
                )
            indexed[numeric_id] = path
        return indexed

    def _discover_scenes(self):
        if not self.ROOT.is_dir():
            raise FileNotFoundError(
                f"FlatRGBDPose root does not exist or is not a directory: {self.ROOT}"
            )
        all_prepared_dirs = sorted(
            path for path in self.ROOT.iterdir() if path.is_dir()
        )
        if not all_prepared_dirs:
            raise ValueError(f"FlatRGBDPose found no scene directories in {self.ROOT}")
        available_scene_names = {path.name for path in all_prepared_dirs}
        unknown_exclusions = self.exclude_scenes - available_scene_names
        if unknown_exclusions:
            raise ValueError(
                "FlatRGBDPose exclude_scenes contains names absent from ROOT: "
                f"{sorted(unknown_exclusions)}"
            )
        prepared_dirs = [
            path
            for path in all_prepared_dirs
            if path.name not in self.exclude_scenes
        ]
        if not prepared_dirs:
            raise ValueError(
                "FlatRGBDPose excluded every scene directory in "
                f"{self.ROOT}"
            )

        prepared_scenes = {}
        for scene_dir in prepared_dirs:
            color_files = self._indexed_files(
                scene_dir, self.color_suffix, "color"
            )
            depth_files = self._indexed_files(
                scene_dir, self.depth_suffix, "depth"
            )
            pose_files = self._indexed_files(scene_dir, self.pose_suffix, "pose")
            if not color_files:
                raise ValueError(
                    f"FlatRGBDPose scene {scene_dir.name!r} has no "
                    f"'frame-*{self.color_suffix}' files"
                )

            color_ids = set(color_files)
            depth_ids = set(depth_files)
            pose_ids = set(pose_files)
            if color_ids != depth_ids or color_ids != pose_ids:
                missing_depth = color_ids - depth_ids
                missing_pose = color_ids - pose_ids
                missing_color = (depth_ids | pose_ids) - color_ids
                raise ValueError(
                    f"FlatRGBDPose scene {scene_dir.name!r} has unmatched frame "
                    f"triplets: missing depth=[{self._format_ids(missing_depth)}], "
                    f"missing pose=[{self._format_ids(missing_pose)}], "
                    f"missing color=[{self._format_ids(missing_color)}]"
                )

            frame_ids = sorted(color_ids)
            prepared_scenes[scene_dir.name] = {
                frame_id: {
                    "frame_id": frame_id,
                    "color_path": color_files[frame_id],
                    "depth_prior_path": depth_files[frame_id],
                    "camera_pose_prior": self._load_pose(
                        pose_files[frame_id],
                        convention=self.pose_convention,
                    ),
                }
                for frame_id in frame_ids
            }

        scenes = []
        ignored_scene_count = 0
        ignored_frame_count = 0
        if self.ROOT_GT is None:
            for scene_name, prepared_frames in prepared_scenes.items():
                frames = [
                    {
                        **frame,
                        "depth_gt_path": frame["depth_prior_path"],
                        "camera_pose_gt": frame["camera_pose_prior"].copy(),
                    }
                    for frame in prepared_frames.values()
                ]
                self._require_enough_frames(scene_name, frames)
                scenes.append({"name": scene_name, "frames": frames})
        else:
            if not self.ROOT_GT.is_dir():
                raise FileNotFoundError(
                    "FlatRGBDPose root_gt does not exist or is not a directory: "
                    f"{self.ROOT_GT}"
                )
            gt_dirs = sorted(
                path
                for path in self.ROOT_GT.iterdir()
                if path.is_dir() and path.name not in self.exclude_scenes
            )
            if not gt_dirs:
                raise ValueError(
                    "FlatRGBDPose found no non-excluded GT scene directories in "
                    f"{self.ROOT_GT}"
                )

            gt_scene_names = {path.name for path in gt_dirs}
            unknown_gt_scenes = gt_scene_names - set(prepared_scenes)
            if unknown_gt_scenes:
                raise ValueError(
                    "FlatRGBDPose root_gt contains scenes absent from ROOT: "
                    f"{sorted(unknown_gt_scenes)}"
                )
            ignored_scene_count = len(set(prepared_scenes) - gt_scene_names)

            for gt_dir in gt_dirs:
                depth_gt_files = self._indexed_files(
                    gt_dir, self.depth_suffix, "GT depth"
                )
                pose_gt_files = self._indexed_files(
                    gt_dir, self.pose_suffix, "GT pose"
                )
                if not depth_gt_files:
                    raise ValueError(
                        f"FlatRGBDPose GT scene {gt_dir.name!r} has no "
                        f"'frame-*{self.depth_suffix}' files"
                    )
                depth_gt_ids = set(depth_gt_files)
                pose_gt_ids = set(pose_gt_files)
                if depth_gt_ids != pose_gt_ids:
                    raise ValueError(
                        f"FlatRGBDPose GT scene {gt_dir.name!r} has unmatched "
                        f"frame pairs: missing depth="
                        f"[{self._format_ids(pose_gt_ids - depth_gt_ids)}], "
                        f"missing pose="
                        f"[{self._format_ids(depth_gt_ids - pose_gt_ids)}]"
                    )

                prepared_frames = prepared_scenes[gt_dir.name]
                missing_prepared = depth_gt_ids - set(prepared_frames)
                if missing_prepared:
                    raise ValueError(
                        f"FlatRGBDPose GT scene {gt_dir.name!r} references "
                        f"frame IDs absent from ROOT: "
                        f"[{self._format_ids(missing_prepared)}]"
                    )
                ignored_frame_count += len(
                    set(prepared_frames) - depth_gt_ids
                )
                frames = []
                for frame_id in sorted(depth_gt_ids):
                    prepared = prepared_frames[frame_id]
                    frames.append(
                        {
                            **prepared,
                            "depth_gt_path": depth_gt_files[frame_id],
                            "camera_pose_gt": self._load_pose(
                                pose_gt_files[frame_id],
                                convention=self.pose_convention_gt,
                            ),
                        }
                    )
                self._require_enough_frames(gt_dir.name, frames)
                scenes.append({"name": gt_dir.name, "frames": frames})

        print(
            f"[FlatRGBDPose:{self.dataset_name}] found {len(scenes)} scenes "
            f"in {self.ROOT}"
        )
        if self.exclude_scenes:
            print(
                f"[FlatRGBDPose:{self.dataset_name}] excluded scenes: "
                f"{', '.join(sorted(self.exclude_scenes))}"
            )
        if self.ROOT_GT is not None:
            print(
                f"[FlatRGBDPose:{self.dataset_name}] GT subset from "
                f"{self.ROOT_GT}: ignored {ignored_scene_count} ROOT-only "
                f"scenes and {ignored_frame_count} ROOT-only frames"
            )
        return scenes

    def _require_enough_frames(self, scene_name, frames):
        required = self.seq_length if self.frame_cutoff is None else self.frame_cutoff
        if len(frames) < required:
            setting = f"seq_length={required}" if self.frame_cutoff is None else f"frame_cutoff={required}"
            raise ValueError(
                f"FlatRGBDPose scene {scene_name!r} has {len(frames)} matched "
                f"frames after GT filtering, but {setting}"
            )

    def __len__(self):
        return len(self.scenes)

    def _load_pose(self, path, *, convention):
        try:
            pose = np.loadtxt(path, dtype=np.float32)
        except (OSError, ValueError) as exc:
            raise ValueError(f"Could not parse FlatRGBDPose pose {path}") from exc
        if pose.shape != (4, 4):
            raise ValueError(
                f"FlatRGBDPose pose {path} must have shape (4, 4), got {pose.shape}"
            )
        if not np.isfinite(pose).all():
            raise ValueError(f"FlatRGBDPose pose {path} contains non-finite values")
        if not np.allclose(
            pose[3], np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), atol=1e-5
        ):
            raise ValueError(
                f"FlatRGBDPose pose {path} has invalid homogeneous bottom row "
                f"{pose[3].tolist()}"
            )
        if convention == "world_to_camera":
            try:
                pose = np.linalg.inv(pose).astype(np.float32)
            except np.linalg.LinAlgError as exc:
                raise ValueError(
                    f"FlatRGBDPose world-to-camera pose {path} is singular"
                ) from exc
        return pose

    def _get_views(self, idx, resolution, rng):
        scene = self.scenes[idx]
        selected = select_frames(
            scene["frames"],
            self.frame_cutoff,
            self.seq_length,
            context=f"FlatRGBDPose scene {scene['name']!r}",
        )

        views = []
        for frame in selected:
            frame_id = frame["frame_id"]
            color_path = frame["color_path"]
            depth_prior_path = frame["depth_prior_path"]
            depth_gt_path = frame["depth_gt_path"]
            rgb_image = imread_cv2(color_path)
            depth_prior_raw = imread_cv2(
                depth_prior_path, cv2.IMREAD_UNCHANGED
            )
            depth_gt_raw = (
                depth_prior_raw.copy()
                if depth_gt_path == depth_prior_path
                else imread_cv2(depth_gt_path, cv2.IMREAD_UNCHANGED)
            )
            if depth_prior_raw.ndim != 2:
                raise ValueError(
                    f"FlatRGBDPose prior depth {depth_prior_path} must be "
                    f"single-channel, got shape {depth_prior_raw.shape}"
                )
            if depth_gt_raw.ndim != 2:
                raise ValueError(
                    f"FlatRGBDPose GT depth {depth_gt_path} must be "
                    f"single-channel, got shape {depth_gt_raw.shape}"
                )
            if (
                rgb_image.shape[:2] != depth_prior_raw.shape
                or rgb_image.shape[:2] != depth_gt_raw.shape
            ):
                raise ValueError(
                    f"FlatRGBDPose RGB/prior/GT depth shape mismatch for scene "
                    f"{scene['name']!r}, frame {frame_id}: "
                    f"rgb={rgb_image.shape[:2]}, "
                    f"prior={depth_prior_raw.shape}, gt={depth_gt_raw.shape}"
                )

            depthmap_prior = np.nan_to_num(
                depth_prior_raw.astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            depthmap_prior /= self.depth_divisor
            depthmap_prior[depthmap_prior <= 0] = 0.0
            depthmap_gt = np.nan_to_num(
                depth_gt_raw.astype(np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
            depthmap_gt /= self.depth_divisor_gt
            depthmap_gt[depthmap_gt <= 0] = 0.0

            stacked_depth = np.stack(
                (depthmap_gt, depthmap_prior),
                axis=-1,
            )
            rgb_image, stacked_depth, intrinsics = (
                self._crop_resize_if_necessary(
                    rgb_image,
                    stacked_depth,
                    self.intrinsics.copy(),
                    resolution,
                    rng=rng,
                    info=str(color_path),
                )
            )
            if stacked_depth.ndim != 3 or stacked_depth.shape[-1] != 2:
                raise ValueError(
                    "FlatRGBDPose joint GT/prior depth resize returned invalid "
                    f"shape {stacked_depth.shape} for {color_path}"
                )
            depthmap_gt = stacked_depth[..., 0]
            depthmap_prior = stacked_depth[..., 1]
            frame_label = f"frame-{frame_id:06d}"
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap_gt.astype(np.float32, copy=False),
                    camera_pose=frame["camera_pose_gt"].copy(),
                    camera_intrinsics=intrinsics.astype(np.float32, copy=False),
                    depthmap_prior=depthmap_prior.astype(
                        np.float32, copy=False
                    ),
                    camera_pose_prior=frame["camera_pose_prior"].copy(),
                    camera_intrinsics_prior=intrinsics.astype(
                        np.float32, copy=True
                    ),
                    dataset=self.dataset_name,
                    label=osp.join(scene["name"], frame_label),
                    instance=str(color_path),
                )
            )
        return views


class DL3DV(BaseStereoViewDataset):
    """Prepared DL3DV scenes in CUT3R's ``scene/dense`` layout.

    Expected per-scene directories are ``dense/rgb``, ``dense/depth``,
    ``dense/cam``, ``dense/sky_mask``, and ``dense/outlier_mask``. RGB and
    masks are PNG files, depths are float NPY arrays, and each NPZ camera file
    contains ``intrinsic`` (3x3) and ``pose`` (4x4, camera-to-world).
    """

    REQUIRED_DIRECTORIES = (
        "rgb",
        "depth",
        "cam",
        "sky_mask",
        "outlier_mask",
    )
    SUFFIXES = {
        "rgb": ".png",
        "depth": ".npy",
        "cam": ".npz",
        "sky_mask": ".png",
        "outlier_mask": ".png",
    }

    def __init__(
        self,
        *,
        ROOT,
        exclude_scenes=None,
        depth_percentile=98.0,
        **kwargs,
    ):
        self.ROOT = Path(ROOT)
        self.exclude_scenes = _validate_exclude_scenes(
            exclude_scenes, "DL3DV"
        )
        if (
            isinstance(depth_percentile, bool)
            or not isinstance(depth_percentile, (int, float))
            or not np.isfinite(depth_percentile)
            or not 0 < float(depth_percentile) <= 100
        ):
            raise ValueError(
                "DL3DV depth_percentile must be finite and in (0, 100], "
                f"got {depth_percentile!r}"
            )
        self.depth_percentile = float(depth_percentile)

        super().__init__(**kwargs)
        if self.split not in (None, "test"):
            raise ValueError(
                "DL3DV prepared benchmark data supports split 'test' or null, "
                f"got {self.split!r}"
            )
        self.scene_frames = self._discover_scene_frames()
        self.scene_list = list(self.scene_frames)
        print(f"[DL3DV] found {len(self.scene_list)} scenes")
        if self.exclude_scenes:
            print(
                "DL3DV excluded scenes: "
                f"{', '.join(sorted(self.exclude_scenes))}"
            )

    def __len__(self):
        return len(self.scene_list)

    def _discover_scene_frames(self):
        if not self.ROOT.is_dir():
            raise FileNotFoundError(f"DL3DV root is not a directory: {self.ROOT}")

        scene_dirs = sorted(path for path in self.ROOT.iterdir() if path.is_dir())
        available_scenes = {path.name for path in scene_dirs}
        unknown_exclusions = self.exclude_scenes - available_scenes
        if unknown_exclusions:
            raise ValueError(
                "DL3DV exclude_scenes contains names absent from ROOT: "
                f"{sorted(unknown_exclusions)}"
            )

        scene_frames = {}
        for scene_dir in scene_dirs:
            if scene_dir.name in self.exclude_scenes:
                continue
            dense_dir = scene_dir / "dense"
            missing_dirs = [
                name
                for name in self.REQUIRED_DIRECTORIES
                if not (dense_dir / name).is_dir()
            ]
            if missing_dirs:
                raise FileNotFoundError(
                    f"DL3DV scene {scene_dir.name!r} is missing dense "
                    f"directories: {missing_dirs}"
                )

            frame_sets = {
                name: {
                    path.stem
                    for path in (dense_dir / name).glob(f"*{self.SUFFIXES[name]}")
                    if path.is_file()
                }
                for name in self.REQUIRED_DIRECTORIES
            }
            reference = frame_sets["rgb"]
            if not reference:
                raise ValueError(
                    f"DL3DV scene {scene_dir.name!r} contains no RGB frames"
                )
            mismatched = {
                name: sorted(reference.symmetric_difference(frame_ids))[:8]
                for name, frame_ids in frame_sets.items()
                if frame_ids != reference
            }
            if mismatched:
                raise ValueError(
                    f"DL3DV scene {scene_dir.name!r} has mismatched frame IDs "
                    f"relative to dense/rgb: {mismatched}"
                )
            scene_frames[scene_dir.name] = sorted(reference)

        if not scene_frames:
            raise ValueError("DL3DV root contains no usable scenes")
        return scene_frames

    @staticmethod
    def _load_mask(path, expected_shape):
        mask = imread_cv2(path, cv2.IMREAD_UNCHANGED)
        if mask.ndim == 3:
            mask = mask[..., 0]
        if mask.shape != expected_shape:
            raise ValueError(
                f"DL3DV mask {path} has shape {mask.shape}, expected "
                f"{expected_shape}"
            )
        return mask >= 127

    def _get_views(self, idx, resolution, rng):
        scene_id = self.scene_list[idx]
        frame_ids = select_frames(
            self.scene_frames[scene_id],
            self.frame_cutoff,
            self.seq_length,
            context=f"DL3DV scene {scene_id!r}",
        )
        dense_dir = self.ROOT / scene_id / "dense"

        views = []
        for frame_id in frame_ids:
            rgb_path = dense_dir / "rgb" / f"{frame_id}.png"
            depth_path = dense_dir / "depth" / f"{frame_id}.npy"
            camera_path = dense_dir / "cam" / f"{frame_id}.npz"

            rgb_image = imread_cv2(rgb_path)
            depthmap = np.load(depth_path, allow_pickle=False).astype(
                np.float32, copy=False
            )
            if depthmap.ndim != 2:
                raise ValueError(
                    f"DL3DV depth {depth_path} must be 2D, got {depthmap.shape}"
                )
            if rgb_image.shape[:2] != depthmap.shape:
                raise ValueError(
                    f"DL3DV RGB/depth shape mismatch for {frame_id}: "
                    f"{rgb_image.shape[:2]} versus {depthmap.shape}"
                )

            with np.load(camera_path, allow_pickle=False) as camera:
                if "intrinsic" not in camera or "pose" not in camera:
                    raise ValueError(
                        f"DL3DV camera {camera_path} must contain intrinsic and pose"
                    )
                intrinsics = camera["intrinsic"].astype(np.float32)
                camera_pose = camera["pose"].astype(np.float32)
            if intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all():
                raise ValueError(
                    f"DL3DV camera {camera_path} has invalid intrinsic matrix"
                )
            if camera_pose.shape != (4, 4) or not np.isfinite(camera_pose).all():
                raise ValueError(
                    f"DL3DV camera {camera_path} has invalid pose matrix"
                )

            depthmap = depthmap.copy()
            depthmap[~np.isfinite(depthmap)] = 0.0
            sky_mask = self._load_mask(
                dense_dir / "sky_mask" / f"{frame_id}.png",
                depthmap.shape,
            )
            outlier_mask = self._load_mask(
                dense_dir / "outlier_mask" / f"{frame_id}.png",
                depthmap.shape,
            )
            depthmap[sky_mask | outlier_mask | (depthmap <= 0)] = 0.0
            valid_depth = depthmap > 0
            if valid_depth.any() and self.depth_percentile < 100:
                threshold = np.percentile(
                    depthmap[valid_depth], self.depth_percentile
                )
                depthmap[depthmap > threshold] = 0.0

            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image,
                depthmap,
                intrinsics,
                resolution,
                rng=rng,
                info=str(rgb_path),
            )
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32, copy=False),
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics.astype(np.float32, copy=False),
                    dataset="dl3dv",
                    label=osp.join(scene_id, frame_id),
                    instance=str(rgb_path),
                    # DL3DV reconstructions have scene-local scale, as in the
                    # original CUT3R training loader.
                    is_metric=False,
                )
            )
        return views


class SevenScenes(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=100,
        test_id=None,
        full_video=False,
        tuple_list=None,
        seq_id=None,
        rebuttal=False,
        shuffle_seed=-1,
        tta_mode='all',
        exclude_scenes=None,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        self.exclude_scenes = _validate_exclude_scenes(
            exclude_scenes, "SevenScenes"
        )
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.seq_id = seq_id
        self.rebuttal = rebuttal
        self.shuffle_seed = shuffle_seed
        self.tta_mode = tta_mode # <--- ADD THIS

        # load all scenes
        self.load_all_tuples(tuple_list)
        self.load_all_scenes(ROOT)

    def __len__(self):
        if self.tuple_list is not None:
            return len(self.tuple_list)
        return len(self.scene_list) * self.num_seq

    def load_all_tuples(self, tuple_list):
        if tuple_list is not None:
            self.tuple_list = tuple_list
            # with open(tuple_path) as f:
            #     self.tuple_list = f.read().splitlines()

        else:
            self.tuple_list = None

    def load_all_scenes(self, base_dir):

        if self.tuple_list is not None:
            tuple_scene_ids = [line.split()[0] for line in self.tuple_list]
            available_scene_ids = set(tuple_scene_ids)
            available_scene_ids.update(
                scene_id.split("/", 1)[0] for scene_id in tuple_scene_ids
            )
            unknown_exclusions = self.exclude_scenes - available_scene_ids
            if unknown_exclusions:
                raise ValueError(
                    "SevenScenes exclude_scenes contains names absent from "
                    f"tuple_list: {sorted(unknown_exclusions)}"
                )
            self.tuple_list = [
                line
                for line in self.tuple_list
                if not _is_excluded_scene(
                    line.split()[0],
                    self.exclude_scenes,
                    include_parent=True,
                )
            ]
            if self.exclude_scenes and not self.tuple_list:
                raise ValueError("SevenScenes exclude_scenes removed every tuple")

            # Use pre-defined simplerecon scene_ids
            self.scene_list = [
                "stairs/seq-06",
                "stairs/seq-02",
                "pumpkin/seq-06",
                "chess/seq-01",
                "heads/seq-02",
                "fire/seq-02",
                "office/seq-03",
                "pumpkin/seq-03",
                "redkitchen/seq-07",
                "chess/seq-02",
                "office/seq-01",
                "redkitchen/seq-01",
                "fire/seq-01",
            ]
            self.scene_list = [
                scene_id
                for scene_id in self.scene_list
                if not _is_excluded_scene(
                    scene_id, self.exclude_scenes, include_parent=True
                )
            ]
            print(f"Found {len(self.scene_list)} sequences in split {self.split}")
            if self.exclude_scenes:
                print(
                    "SevenScenes excluded scenes: "
                    f"{', '.join(sorted(self.exclude_scenes))}"
                )
            return

        scenes = sorted(
            scene
            for scene in os.listdir(base_dir)
            if osp.isdir(osp.join(base_dir, scene))
        )

        if self.split is None:
            split_files = ("TrainSplit.txt", "TestSplit.txt")
        else:
            try:
                split_files = (
                    {"train": "TrainSplit.txt", "test": "TestSplit.txt"}[
                        self.split
                    ],
                )
            except KeyError as exc:
                raise ValueError(
                    "SevenScenes split must be 'train', 'test', or null, "
                    f"got {self.split!r}"
                ) from exc
        print(f"file_split: {' + '.join(split_files)}")

        available_scene_ids = set(scenes)
        selected_scene_ids = []
        for scene in scenes:
            # A null split means the union of the official train and test
            # sequence lists. Preserve their file order while avoiding a
            # duplicate if a custom dataset lists a sequence in both files.
            scene_sequence_ids = []
            seen_sequence_ids = set()
            for split_file in split_files:
                with open(osp.join(base_dir, scene, split_file)) as f:
                    for raw_seq_id in f.read().splitlines():
                        # Split files commonly use names such as "sequence1".
                        num_part = "".join(filter(str.isdigit, raw_seq_id))
                        seq_id = f"seq-{num_part.zfill(2)}"
                        if seq_id not in seen_sequence_ids:
                            seen_sequence_ids.add(seq_id)
                            scene_sequence_ids.append(seq_id)

            for seq_id in scene_sequence_ids:
                full_scene_id = f"{scene}/{seq_id}"
                available_scene_ids.add(full_scene_id)
                if self.test_id is not None and scene != self.test_id:
                    continue
                if self.seq_id is not None and seq_id != self.seq_id:
                    continue
                selected_scene_ids.append(full_scene_id)

        unknown_exclusions = self.exclude_scenes - available_scene_ids
        if unknown_exclusions:
            raise ValueError(
                "SevenScenes exclude_scenes contains names absent from ROOT: "
                f"{sorted(unknown_exclusions)}"
            )
        self.scene_list = [
            scene_id
            for scene_id in selected_scene_ids
            if not _is_excluded_scene(
                scene_id, self.exclude_scenes, include_parent=True
            )
        ]
        if selected_scene_ids and not self.scene_list:
            raise ValueError("SevenScenes exclude_scenes removed every sequence")

        # self.scene_list = self.scene_list[:10]
        print(f"Found {len(self.scene_list)} sequences in split {self.split}")
        if self.exclude_scenes:
            print(
                "SevenScenes excluded scenes: "
                f"{', '.join(sorted(self.exclude_scenes))}"
            )

    def _get_views(self, idx, resolution, rng):

        if self.tuple_list is not None:
            line = self.tuple_list[idx].split(" ")
            scene_id = line[0]
            img_idxs = line[1:]

        else:
            scene_id = self.scene_list[idx // self.num_seq]
            seq_id = idx % self.num_seq

            data_path = osp.join(self.ROOT, scene_id)
            num_files = len([name for name in os.listdir(data_path) if "color" in name])
            img_idxs = [f"{i:06d}" for i in range(num_files)]
        midpoint = len(img_idxs) // 2
        
        if self.tta_mode == 'train':
            img_idxs = img_idxs[:midpoint]  # First half
        elif self.tta_mode == 'test':
            img_idxs = img_idxs[midpoint:]  # Second half

        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"SevenScenes scene {scene_id!r}",
        )

        # Intrinsics used in SimpleRecon
        fx, fy, cx, cy = 525, 525, 320, 240
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        views = []
        # img_idxs = img_idxs[:4]
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs)

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()
            impath = osp.join(self.ROOT, scene_id, f"frame-{im_idx}.color.png")
            depthpath = osp.join(self.ROOT, scene_id, f"frame-{im_idx}.depth.proj.png")
            posepath = osp.join(self.ROOT, scene_id, f"frame-{im_idx}.pose.txt")

            rgb_image = imread_cv2(impath)
            depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            depthmap[depthmap == 65535] = 0
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / 1000.0
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            camera_pose = np.loadtxt(posepath).astype(np.float32)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="7scenes",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,
                )
            )
        return views

class NRGBD(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=100,
        test_id=None,
        full_video=False,
        tuple_list=None,
        seq_id=None,
        rebuttal=False,
        shuffle_seed=-1,
        seq_length=1,
        exclude_scenes=None,
        *args,
        ROOT,
        **kwargs,
    ):

        self.ROOT = ROOT
        self.exclude_scenes = _validate_exclude_scenes(
            exclude_scenes, "NRGBD"
        )
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.seq_id = seq_id
        self.rebuttal = rebuttal
        self.shuffle_seed = shuffle_seed

        # load all scenes
        self.load_all_tuples(tuple_list)
        self.load_all_scenes(ROOT)
        self.seq_length = seq_length

    def __len__(self):
        if self.tuple_list is not None:
            return len(self.tuple_list)
        return len(self.scene_list) * self.num_seq

    def load_all_tuples(self, tuple_list):
        if tuple_list is not None:
            self.tuple_list = tuple_list
            # with open(tuple_path) as f:
            #     self.tuple_list = f.read().splitlines()

        else:
            self.tuple_list = None

    def load_all_scenes(self, base_dir):

        scenes = sorted([
            d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))
        ])
        available_scene_names = set(scenes)
        unknown_exclusions = self.exclude_scenes - available_scene_names
        if unknown_exclusions:
            raise ValueError(
                "NRGBD exclude_scenes contains names absent from ROOT: "
                f"{sorted(unknown_exclusions)}"
            )

        if self.test_id is not None:
            selected_scenes = [self.test_id]

        else:
            selected_scenes = scenes

        self.scene_list = [
            scene
            for scene in selected_scenes
            if not _is_excluded_scene(scene, self.exclude_scenes)
        ]
        if selected_scenes and not self.scene_list:
            raise ValueError("NRGBD exclude_scenes removed every scene")

        if self.tuple_list is not None:
            self.tuple_list = [
                line
                for line in self.tuple_list
                if not _is_excluded_scene(
                    line.split()[0], self.exclude_scenes
                )
            ]
            if self.exclude_scenes and not self.tuple_list:
                raise ValueError("NRGBD exclude_scenes removed every tuple")

        print(f"Found {len(self.scene_list)} sequences in split {self.split}")
        if self.exclude_scenes:
            print(
                "NRGBD excluded scenes: "
                f"{', '.join(sorted(self.exclude_scenes))}"
            )

    def load_poses(self, path):
        file = open(path, "r")
        lines = file.readlines()
        file.close()
        poses = []
        valid = []
        lines_per_matrix = 4
        for i in range(0, len(lines), lines_per_matrix):
            if "nan" in lines[i]:
                valid.append(False)
                poses.append(np.eye(4, 4, dtype=np.float32).tolist())
            else:
                valid.append(True)
                pose_floats = [
                    [float(x) for x in line.split()]
                    for line in lines[i : i + lines_per_matrix]
                ]
                poses.append(pose_floats)

        return np.array(poses, dtype=np.float32), valid

    def _get_views(self, idx, resolution, rng):

        if self.tuple_list is not None:
            line = self.tuple_list[idx].split(" ")
            scene_id = line[0]
            img_idxs = line[1:]

        else:
            scene_id = self.scene_list[idx // self.num_seq]

            num_files = len(os.listdir(os.path.join(self.ROOT, scene_id, "images")))
            img_idxs = [f"{i}" for i in range(num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"NRGBD scene {scene_id!r}",
        )

        fx, fy, cx, cy = 554.2562584220408, 554.2562584220408, 320, 240
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        posepath = osp.join(self.ROOT, scene_id, f"poses.txt")
        camera_poses, valids = self.load_poses(posepath)

        # img_idxs = img_idxs[:self.seq_length]
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs, self.seq_length, self.shuffle_seed)
            self.shuffle_seed += 1

        views = []

        # imgs_idxs = imgs_idxs[:self.seq_length]

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, "images", f"img{im_idx}.png")
            depthpath = osp.join(self.ROOT, scene_id, "depth", f"depth{im_idx}.png")

            rgb_image = imread_cv2(impath)
            depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / 1000.0
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            camera_pose = camera_poses[int(im_idx)]
            # gl to cv
            camera_pose[:, 1:3] *= -1.0
            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="nrgbd",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,
                )
            )

        return views

class KITTI(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.sample_pairs = sample_pairs
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal

        self.img_folder = 'image_gathered'
        self.depth_folder = 'groundtruth_depth_gathered'
        self.pose_folder = 'pose_gathered'
        self.seq_length = seq_length

        # load all scenes
        self.load_all_scenes(osp.join(ROOT, self.img_folder))

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        self.scene_list = sorted(os.listdir(base_dir))

        print(f"[KITTI] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]
        data_path = osp.join(self.ROOT, self.img_folder,scene_id)
        num_files = len(os.listdir(data_path))
        # because in kitti frames start with idx=5
        img_idxs = [f"{i:010d}" for i in range(5, num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"KITTI scene {scene_id!r}",
        )

        fx, fy, cx, cy = 721, 721, 596, 150
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        views = []
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs, self.seq_length, self.shuffle_seed)
            self.shuffle_seed += 1

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, self.img_folder, scene_id, f"{im_idx}.png")
            depthpath = osp.join(self.ROOT, self.depth_folder, scene_id, f"{im_idx}.png")
            posepath = osp.join(self.ROOT, self.pose_folder, scene_id, f"{im_idx}.txt")

            rgb_image = imread_cv2(impath)
            depthmap = imread_cv2(depthpath, cv2.IMREAD_UNCHANGED)
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            depthmap[depthmap == 65535] = 0
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0) / 1000.0
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            camera_pose = np.loadtxt(posepath).astype(np.float32)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="KITTI",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,

                )
            )
        return views


class KITTIOdometry(BaseStereoViewDataset):
    """KITTI Odometry using image_2, sparse Velodyne depth, and GT poses."""

    DEFAULT_SEQUENCES = (
        "00",
        "01",
        "02",
        "03",
        "05",
        "06",
        "07",
        "08",
        "09",
        "10",
    )

    def __init__(
        self,
        num_seq=1,
        full_video=True,
        sequences=None,
        camera_id=2,
        max_depth=80.0,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = Path(ROOT)
        self.num_seq = int(num_seq)
        self.full_video = full_video
        self.camera_id = int(camera_id)
        self.max_depth = float(max_depth)
        if self.num_seq <= 0:
            raise ValueError(f"num_seq must be positive, got {num_seq}")
        if self.camera_id != 2:
            raise ValueError("KITTIOdometry currently supports only camera_id=2")
        if self.max_depth <= 0:
            raise ValueError(f"max_depth must be positive, got {max_depth}")
        super().__init__(*args, **kwargs)

        raw_sequences = self.DEFAULT_SEQUENCES if sequences is None else sequences
        self.sequence_ids = tuple(f"{int(sequence):02d}" for sequence in raw_sequences)
        if not self.sequence_ids:
            raise ValueError("KITTIOdometry requires at least one sequence")
        if len(self.sequence_ids) != len(set(self.sequence_ids)):
            raise ValueError(
                f"KITTIOdometry sequence list contains duplicates: {self.sequence_ids}"
            )

        sequence_root = self.ROOT / "sequences"
        if not sequence_root.is_dir():
            raise FileNotFoundError(
                f"KITTIOdometry sequences directory does not exist: {sequence_root}"
            )
        self._all_calibrations = {
            path.parent.name: read_calibration(path)
            for path in sorted(sequence_root.glob("*/calib.txt"))
        }
        self.scenes = [self._load_sequence(sequence) for sequence in self.sequence_ids]
        print(f"[KITTIOdometry] found {len(self.scenes)} sequences")

    def __len__(self):
        return len(self.scenes) * self.num_seq

    @staticmethod
    def _numeric_files(directory, suffix):
        files = list(directory.glob(f"*{suffix}"))
        invalid = [path.name for path in files if not path.stem.isdigit()]
        if invalid:
            raise ValueError(
                f"KITTIOdometry found non-numeric frame names in {directory}: {invalid}"
            )
        return sorted(files, key=lambda path: int(path.stem))

    def _load_sequence(self, sequence):
        sequence_dir = self.ROOT / "sequences" / sequence
        image_dir = sequence_dir / f"image_{self.camera_id}"
        velodyne_dir = sequence_dir / "velodyne"
        pose_path = self.ROOT / "poses" / f"{sequence}.txt"
        calibration_path = sequence_dir / "calib.txt"
        for path in (sequence_dir, image_dir, velodyne_dir):
            if not path.is_dir():
                raise FileNotFoundError(
                    f"KITTIOdometry sequence {sequence!r} directory is missing: {path}"
                )
        for path in (pose_path, calibration_path):
            if not path.is_file():
                raise FileNotFoundError(
                    f"KITTIOdometry sequence {sequence!r} file is missing: {path}"
                )

        image_paths = self._numeric_files(image_dir, ".png")
        velodyne_paths = self._numeric_files(velodyne_dir, ".bin")
        poses_camera0_to_world = load_poses(pose_path)
        counts = (len(image_paths), len(velodyne_paths), len(poses_camera0_to_world))
        if len(set(counts)) != 1:
            raise ValueError(
                f"KITTIOdometry sequence {sequence!r} has misaligned counts: "
                f"images={counts[0]}, velodyne={counts[1]}, poses={counts[2]}"
            )

        image_stems = [path.stem for path in image_paths]
        velodyne_stems = [path.stem for path in velodyne_paths]
        if image_stems != velodyne_stems:
            raise ValueError(
                f"KITTIOdometry sequence {sequence!r} image and Velodyne frame "
                "identifiers do not match"
            )
        expected_indices = list(range(len(image_stems)))
        if [int(stem) for stem in image_stems] != expected_indices:
            raise ValueError(
                f"KITTIOdometry sequence {sequence!r} frame identifiers must be "
                "contiguous from 000000 to align with pose rows"
            )

        calibration = self._all_calibrations[sequence]
        intrinsics, camera2_from_camera0 = camera2_parameters(calibration)
        camera0_from_velodyne = resolve_velodyne_to_camera0(
            sequence, calibration, self._all_calibrations
        )
        camera2_from_velodyne = camera2_from_camera0 @ camera0_from_velodyne
        camera0_from_camera2 = np.linalg.inv(camera2_from_camera0)

        candidates = list(
            zip(image_stems, image_paths, velodyne_paths, poses_camera0_to_world)
        )
        selected = select_frames(
            candidates,
            self.frame_cutoff,
            self.seq_length,
            context=f"KITTIOdometry sequence {sequence!r}",
        )
        return {
            "sequence": sequence,
            "frames": selected,
            "intrinsics": intrinsics.astype(np.float32),
            "camera2_from_velodyne": camera2_from_velodyne,
            "camera0_from_camera2": camera0_from_camera2,
        }

    def _get_views(self, idx, resolution, rng):
        scene = self.scenes[idx // self.num_seq]
        views = []
        for frame_id, image_path, velodyne_path, camera0_to_world in scene["frames"]:
            rgb_image = imread_cv2(image_path)
            raw_points = np.fromfile(velodyne_path, dtype=np.float32)
            if raw_points.size % 4:
                raise ValueError(
                    f"KITTIOdometry Velodyne file {velodyne_path} contains "
                    f"{raw_points.size} float values, which is not divisible by 4"
                )
            points = raw_points.reshape(-1, 4)
            depthmap = project_velodyne_to_depth(
                points,
                rgb_image.shape[:2],
                scene["intrinsics"],
                scene["camera2_from_velodyne"],
                max_depth=self.max_depth,
            )
            camera_pose = (
                camera0_to_world @ scene["camera0_from_camera2"]
            ).astype(np.float32)
            rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                rgb_image,
                depthmap,
                scene["intrinsics"],
                resolution,
                rng=rng,
                info=str(image_path),
            )
            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32, copy=False),
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics.astype(np.float32, copy=False),
                    dataset="KITTIOdometry",
                    label=osp.join(scene["sequence"], frame_id),
                    instance=str(image_path),
                )
            )
        return views


class Sintel(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.sample_pairs = sample_pairs
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal

        self.img_folder = 'final'
        self.depth_folder = 'depth'
        self.pose_folder = 'camdata_left'
        self.seq_length = seq_length

        # load all scenes
        self.load_all_scenes(osp.join(ROOT, self.img_folder))

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        self.scene_list = sorted(os.listdir(base_dir))

        self.scene_list = [
            "alley_2",
            "ambush_4",
            "ambush_5",
            "ambush_6",
            "cave_2",
            "cave_4",
            "market_2",
            "market_5",
            "market_6",
            "shaman_3",
            "sleeping_1",
            "sleeping_2",
            "temple_2",
            # "temple_3",
        ]

        print(f"[Sintel] found {len(self.scene_list)} scenes")

    def sintel_cam_read(self, filename):
        """Read camera data, return (M,N) tuple.

        M is the intrinsic matrix, N is the extrinsic matrix, so that

        x = M*N*X,
        with x being a point in homogeneous image pixel coordinates, X being a
        point in homogeneous world coordinates.
        """
        TAG_FLOAT = 202021.25

        f = open(filename, "rb")
        check = np.fromfile(f, dtype=np.float32, count=1)[0]
        assert (
            check == TAG_FLOAT
        ), " cam_read:: Wrong tag in flow file (should be: {0}, is: {1}). Big-endian machine? ".format(
            TAG_FLOAT, check
        )
        M = np.fromfile(f, dtype="float64", count=9).reshape((3, 3))
        N = np.fromfile(f, dtype="float64", count=12).reshape((3, 4))
        N = np.concatenate((N, np.array([[0,0,0,1]])), axis=0)
        return M.astype(np.float32), N.astype(np.float32)

    def sintel_depth_read(self, filename):
        """Read depth data from file, return as numpy array."""
        TAG_FLOAT = 202021.25

        f = open(filename, "rb")
        check = np.fromfile(f, dtype=np.float32, count=1)[0]
        assert (
            check == TAG_FLOAT
        ), " depth_read:: Wrong tag in flow file (should be: {0}, is: {1}). Big-endian machine? ".format(
            TAG_FLOAT, check
        )
        width = np.fromfile(f, dtype=np.int32, count=1)[0]
        height = np.fromfile(f, dtype=np.int32, count=1)[0]
        size = width * height
        assert (
            width > 0 and height > 0 and size > 1 and size < 100000000
        ), " depth_read:: Wrong input size (width = {0}, height = {1}).".format(
            width, height
        )
        depth = np.fromfile(f, dtype=np.float32, count=-1).reshape((height, width))
        return depth

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]
        data_path = osp.join(self.ROOT, self.img_folder,scene_id)
        num_files = len(os.listdir(data_path))
        # because in kitti frames start with idx=5
        img_idxs = [f"{i:04d}" for i in range(1, num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"Sintel scene {scene_id!r}",
        )

        fx, fy, cx, cy = 800.0, 800.0, 511.5, 217.5
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        views = []
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs, self.seq_length, self.shuffle_seed)
            self.shuffle_seed += 1

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, self.img_folder, scene_id, f"frame_{im_idx}.png")
            depthpath = osp.join(self.ROOT, self.depth_folder, scene_id, f"frame_{im_idx}.dpt")
            campath = osp.join(self.ROOT, self.pose_folder, scene_id, f"frame_{im_idx}.cam")

            camera_intrinsics, camera_pose = self.sintel_cam_read(campath)
            rgb_image = imread_cv2(impath)
            depthmap = self.sintel_depth_read(depthpath)
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="Sintel",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,
                    camera_only=False,
                    is_metric=True,
                    sky_mask = depthmap < 0,
                )
            )
        return views

class Bonn(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.sample_pairs = sample_pairs
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal

        self.img_folder = 'rgb_110'
        self.depth_folder = 'depth_110'
        self.gt_file = 'groundtruth_110.txt'
        self.seq_length = seq_length

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        self.scene_list = sorted(os.listdir(base_dir))[:10]

        # self.scene_list.e

        print(f"[Bonn] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]

        data_path = osp.join(self.ROOT, scene_id, self.img_folder)

        num_files = len(os.listdir(data_path))

        # img_idxs = os.listdir(data_path)
        img_idxs = [i for i in range(num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"Bonn scene {scene_id!r}",
        )

        fx, fy, cx, cy = 543, 543, 316, 238
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        img_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.img_folder)))
        depth_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.depth_folder)))

        views = []
        # img_idxs = img_idxs[:self.seq_length]
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs)

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, self.img_folder, img_names[im_idx])
            depthpath = osp.join(self.ROOT, scene_id, self.depth_folder, depth_names[im_idx])

            depthmap = np.asarray(Image.open(depthpath))
            depthmap = depthmap.astype(np.float32) / 5000.0
            depthmap[depthmap == 0] = -1.0
            # depthmap[depthmap > 10] = 0
            # depthmap[depthmap < 1e-3] = 0

            rgb_image = imread_cv2(impath)
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            gt_file_path = osp.join(self.ROOT, scene_id, self.gt_file)

            # pose in format: [tx,ty,tz,qx,qy,qz,qw]
            with open(gt_file_path) as f:
                gt_file_txt = f.read().splitlines()

                pose_i = gt_file_txt[im_idx].split()
                _,tx,ty,tz,qx,qy,qz,qw = pose_i

                camera_pose = np.eye(4)
                r = R.from_quat([qx, qy, qz, qw])
                camera_pose[:3,:3] = r.as_matrix()
                camera_pose[0,3] = tx
                camera_pose[1,3] = ty
                camera_pose[2,3] = tz

                camera_pose = np.linalg.inv(camera_pose)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics,
                    dataset="Bonn",
                    label=osp.join(scene_id, str(im_idx)),
                    instance=impath,
                )
            )
        return views
    
class Waymo(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.sample_pairs = sample_pairs
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal

        # self.img_folder = 'rgb_110'
        # self.depth_folder = 'depth_110'
        # self.gt_file = 'groundtruth_110.txt'
        self.seq_length = seq_length

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        # self.scene_list = sorted(os.listdir(base_dir))[:10]

        self.scene_list = sorted([fold for fold in os.listdir(base_dir) if fold.endswith('tfrecord')])[1:21]

        # self.scene_list.pop(29)
        # self.scene_list.pop(40)
        # self.scene_list.pop(90)
        # self.scene_list.pop(3)

        print(f"[Waymo] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]

        data_path = osp.join(self.ROOT, scene_id)

        img_names = sorted([filename for filename in os.listdir(osp.join(self.ROOT, scene_id)) if filename.endswith('.jpg')])
        depth_names = sorted([filename for filename in os.listdir(osp.join(self.ROOT, scene_id)) if filename.endswith('.exr')])
        cam_names = sorted([filename for filename in os.listdir(osp.join(self.ROOT, scene_id)) if filename.endswith('.npz')])

        num_files = min(len(img_names), len(depth_names), len(cam_names))
        img_idxs = select_frames(
            list(range(num_files)),
            self.frame_cutoff,
            self.seq_length,
            context=f"Waymo scene {scene_id!r}",
        )

        fx, fy, cx, cy = 549.92523, 549.92523, 259.4378, 62.99191
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        camera_params = np.load(osp.join(data_path, cam_names[0]))

        intrinsics = np.float32(camera_params["intrinsics"])
        camera_pose = np.float32(camera_params["cam2world"])

        views = []
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs, self.seq_length, self.shuffle_seed)
            self.shuffle_seed += 1

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, img_names[im_idx])
            depthpath = osp.join(self.ROOT, scene_id, depth_names[im_idx])

            depthmap = imread_cv2(depthpath)
            rgb_image = imread_cv2(impath)
            
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            camerapath = osp.join(self.ROOT, scene_id, cam_names[im_idx])
            camera_params = np.load(osp.join(data_path, camerapath))

            intrinsics = np.float32(camera_params["intrinsics"])
            camera_pose = np.float32(camera_params["cam2world"])

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
            else:
                
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics,
                    dataset="Waymo",
                    label=osp.join(scene_id, str(im_idx)),
                    instance=impath,
                    camera_only=False,
                    is_metric=True,
                    sky_mask = depthmap < 0,
                )
            )
        return views

class DTU(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=49,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.sample_pairs = sample_pairs

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq

    def load_all_scenes(self, base_dir):

        if self.test_id is None:
            self.scene_list = os.listdir(osp.join(base_dir))
            print(f"Found {len(self.scene_list)} scenes in split {self.split}")

        else:
            if isinstance(self.test_id, list):
                self.scene_list = self.test_id
            else:
                self.scene_list = [self.test_id]

            print(f"Test_id: {self.test_id}")

    def load_cam_mvsnet(self, file, interval_scale=1):
        """read camera txt file"""
        cam = np.zeros((2, 4, 4))
        words = file.read().split()
        # read extrinsic
        for i in range(0, 4):
            for j in range(0, 4):
                extrinsic_index = 4 * i + j + 1
                cam[0][i][j] = words[extrinsic_index]

        # read intrinsic
        for i in range(0, 3):
            for j in range(0, 3):
                intrinsic_index = 3 * i + j + 18
                cam[1][i][j] = words[intrinsic_index]

        if len(words) == 29:
            cam[1][3][0] = words[27]
            cam[1][3][1] = float(words[28]) * interval_scale
            cam[1][3][2] = 192
            cam[1][3][3] = cam[1][3][0] + cam[1][3][1] * cam[1][3][2]
        elif len(words) == 30:
            cam[1][3][0] = words[27]
            cam[1][3][1] = float(words[28]) * interval_scale
            cam[1][3][2] = words[29]
            cam[1][3][3] = cam[1][3][0] + cam[1][3][1] * cam[1][3][2]
        elif len(words) == 31:
            cam[1][3][0] = words[27]
            cam[1][3][1] = float(words[28]) * interval_scale
            cam[1][3][2] = words[29]
            cam[1][3][3] = words[30]
        else:
            cam[1][3][0] = 0
            cam[1][3][1] = 0
            cam[1][3][2] = 0
            cam[1][3][3] = 0

        extrinsic = cam[0].astype(np.float32)
        intrinsic = cam[1].astype(np.float32)

        return intrinsic, extrinsic

    def _get_views(self, idx, resolution, rng):
        scene_id = self.scene_list[idx // self.num_seq]
        seq_id = idx % self.num_seq

        image_path = osp.join(self.ROOT, scene_id, "images")
        depth_path = osp.join(self.ROOT, scene_id, "depths")
        mask_path = osp.join(self.ROOT, scene_id, "binary_masks")
        cam_path = osp.join(self.ROOT, scene_id, "cams")
        pairs_path = osp.join(self.ROOT, scene_id, "pair.txt")

        if not self.full_video:
            img_idxs = self.sample_pairs(pairs_path, seq_id)
        else:
            img_idxs = sorted(os.listdir(image_path))
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"DTU scene {scene_id!r}",
        )

        views = []
        # img_idxs = img_idxs[:self.seq_length]
        imgs_idxs = deque(img_idxs)

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()
            impath = osp.join(image_path, im_idx)
            depthpath = osp.join(depth_path, im_idx.replace(".jpg", ".npy"))
            campath = osp.join(cam_path, im_idx.replace(".jpg", "_cam.txt"))
            maskpath = osp.join(mask_path, im_idx.replace(".jpg", ".png"))

            rgb_image = imread_cv2(impath)
            depthmap = np.load(depthpath)
            depthmap = np.nan_to_num(depthmap.astype(np.float32), 0.0)

            mask = imread_cv2(maskpath, cv2.IMREAD_UNCHANGED) / 255.0
            mask = mask.astype(np.float32)

            mask[mask > 0.5] = 1.0
            mask[mask < 0.5] = 0.0

            mask = cv2.resize(
                mask,
                (depthmap.shape[1], depthmap.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
            kernel = np.ones((10, 10), np.uint8)  # Define the erosion kernel
            mask = cv2.erode(mask, kernel, iterations=1)
            depthmap = depthmap * mask

            cur_intrinsics, camera_pose = self.load_cam_mvsnet(open(campath, "r"))
            intrinsics = cur_intrinsics[:3, :3]
            camera_pose = np.linalg.inv(camera_pose)

            camera_pose[:3,3] /= 100

            # intrinsics[0][0] *= 100
            # intrinsics[1][1] *= 100

            if resolution != (224, 224):
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            depthmap /= 100.0

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="dtu",
                    label=osp.join(scene_id, im_idx),
                    instance=impath,
                )
            )

        return views


class Scannet(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal
        self.seq_length = seq_length

        self.img_folder = 'color_90'
        self.depth_folder = 'depth_90'
        self.gt_folder = 'pose_90'

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        self.scene_list = sorted(os.listdir(base_dir))#[20:30]

        print(f"[Scannet] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]

        data_path = osp.join(self.ROOT, scene_id, self.img_folder)
        num_files = len(os.listdir(data_path))

        # img_idxs = os.listdir(data_path)
        img_idxs = [i for i in range(num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"Scannet scene {scene_id!r}",
        )

        fx, fy, cx, cy = 578, 578, 319, 243
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        img_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.img_folder)))
        depth_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.depth_folder)))
        pose_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.gt_folder)))

        views = []
        # img_idxs = img_idxs[:self.seq_length]
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs)

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, self.img_folder, img_names[im_idx])
            depthpath = osp.join(self.ROOT, scene_id, self.depth_folder, depth_names[im_idx])
            posepath = osp.join(self.ROOT, scene_id, self.gt_folder, pose_names[im_idx])

            rgb_image = imread_cv2(impath)

            # depthmap = np.asarray(Image.open(depthpath))
            depthmap = imread_cv2(
                osp.join(depthpath), cv2.IMREAD_UNCHANGED
            )
            depthmap = depthmap.astype(np.float32) / 1000.0
            depthmap[~np.isfinite(depthmap)] = 0  # invalid

            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            camera_pose = np.loadtxt(posepath).astype(np.float32)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="Scannet",
                    label=osp.join(scene_id, str(im_idx)),
                    instance=impath,
                )
            )
        return views


class ScannetSmall(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal
        self.seq_length = seq_length

        self.img_folder = 'color'
        self.depth_folder = 'depth'
        self.gt_folder = 'cam'

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq

    def load_all_scenes(self, base_dir):

        self.scene_list = sorted(os.listdir(base_dir))

        print(f"[Scannet] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]

        data_path = osp.join(self.ROOT, scene_id, self.img_folder)
        num_files = len(os.listdir(data_path))

        # img_idxs = os.listdir(data_path)
        img_idxs = [i for i in range(num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"ScannetSmall scene {scene_id!r}",
        )

        fx, fy, cx, cy = 578, 578, 319, 243
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        img_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.img_folder)))
        depth_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.depth_folder)))
        pose_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.gt_folder)))

        views = []
        # img_idxs = img_idxs[:self.seq_length]
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs)

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, self.img_folder, img_names[im_idx])
            depthpath = osp.join(self.ROOT, scene_id, self.depth_folder, depth_names[im_idx])
            posepath = osp.join(self.ROOT, scene_id, self.gt_folder, pose_names[im_idx])

            rgb_image = imread_cv2(impath)

            # depthmap = np.asarray(Image.open(depthpath))
            depthmap = imread_cv2(
                osp.join(depthpath), cv2.IMREAD_UNCHANGED
            )
            depthmap = depthmap.astype(np.float32) / 1000.0
            depthmap[~np.isfinite(depthmap)] = 0  # invalid

            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            camera_pose = np.load(posepath)["pose"].astype(np.float32)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="Scannet",
                    label=osp.join(scene_id, str(im_idx)),
                    instance=impath,
                )
            )
        return views

class ScannetPP(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT

        super().__init__(*args, **kwargs)
        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal

        self.img_folder = 'images'
        self.depth_folder = 'depth'

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        self.scene_list = [scene_name for scene_name in sorted(os.listdir(base_dir)) if os.path.isdir(os.path.join(base_dir, scene_name))][:20]

        print(f"[Scannet] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]
        scene_dir = os.path.join(self.ROOT, scene_id)

        metadata_path = os.path.join(scene_dir, "new_scene_metadata.npz")
        with np.load(metadata_path, allow_pickle=True) as data:
            imgs = data["images"]

            intrinsics = data["intrinsics"]
            traj = data["trajectories"]

            available_count = min(len(imgs), len(intrinsics), len(traj))
            selected_positions = select_frame_positions(
                available_count,
                self.frame_cutoff,
                self.seq_length,
                context=f"ScannetPP scene {scene_id!r}",
            )
            img_idxs_all = imgs[selected_positions]
            intrinsics_all = intrinsics[selected_positions]
            traj_all = traj[selected_positions]

        views = []
        # img_idxs = img_idxs[:self.seq_length]
        selected_frames = deque(zip(img_idxs_all, intrinsics_all, traj_all))
        if self.shuffle_seed >= 0:
            selected_frames = shuffle_deque(selected_frames, seed=self.shuffle_seed)

        while len(selected_frames) > 0:
            im_idx, intrinsics, camera_pose = selected_frames.popleft()

            impath = osp.join(self.ROOT, scene_id, self.img_folder, im_idx) + ".jpg"
            depthpath = osp.join(self.ROOT, scene_id, self.depth_folder, im_idx) + ".png"
            
            rgb_image = imread_cv2(impath)
            depthmap = imread_cv2(
                osp.join(depthpath), cv2.IMREAD_UNCHANGED
            )
            depthmap = depthmap.astype(np.float32) / 1000.0
            depthmap[~np.isfinite(depthmap)] = 0  # invalid

            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            camera_pose = camera_pose.astype(np.float32)
            intrinsics = intrinsics.astype(np.float32)

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,
                    camera_intrinsics=intrinsics,
                    dataset="Scannet",
                    label=osp.join(scene_id, str(im_idx)),
                    instance=impath,
                )
            )
        return views

class Tum(BaseStereoViewDataset):
    def __init__(
        self,
        num_seq=1,
        num_frames=5,
        min_thresh=10,
        max_thresh=30,
        test_id=None,
        full_video=False,
        sample_pairs=False,
        shuffle_seed=-1,
        rebuttal=False,
        seq_length=1,
        *args,
        ROOT,
        **kwargs,
    ):
        self.ROOT = ROOT
        super().__init__(*args, **kwargs)

        self.num_seq = num_seq
        self.num_frames = num_frames
        self.max_thresh = max_thresh
        self.min_thresh = min_thresh
        self.test_id = test_id
        self.full_video = full_video
        self.sample_pairs = sample_pairs
        self.shuffle_seed = shuffle_seed
        self.rebuttal = rebuttal

        self.img_folder = 'rgb_90'
        self.depth_folder = 'depth_90'
        self.gt_file = 'groundtruth_90.txt'
        self.seq_length = seq_length

        # load all scenes
        self.load_all_scenes(ROOT)

    def __len__(self):
        return len(self.scene_list) * self.num_seq
    
    def load_all_scenes(self, base_dir):

        self.scene_list = os.listdir(base_dir)

        print(f"[Tum] found {len(self.scene_list)} scenes")

    def _get_views(self, idx, resolution, rng):

        scene_id = self.scene_list[idx // self.num_seq]

        data_path = osp.join(self.ROOT, scene_id, self.img_folder)
        num_files = len(os.listdir(data_path))

        # img_idxs = os.listdir(data_path)
        img_idxs = [i for i in range(num_files)]
        img_idxs = select_frames(
            img_idxs,
            self.frame_cutoff,
            self.seq_length,
            context=f"Tum scene {scene_id!r}",
        )

        fx, fy, cx, cy = 542.822841, 542.576870, 315.593520, 237.756098
        intrinsics_ = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float32)

        img_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.img_folder)))
        depth_names = sorted(os.listdir(osp.join(self.ROOT, scene_id, self.depth_folder)))

        views = []
        # img_idxs = img_idxs[:self.seq_length]
        imgs_idxs = deque(img_idxs)
        if self.shuffle_seed >= 0:
            imgs_idxs = shuffle_deque(imgs_idxs, self.seq_length, self.shuffle_seed)
            self.shuffle_seed += 1

        while len(imgs_idxs) > 0:
            im_idx = imgs_idxs.popleft()

            impath = osp.join(self.ROOT, scene_id, self.img_folder, img_names[im_idx])
            depthpath = osp.join(self.ROOT, scene_id, self.depth_folder, depth_names[im_idx])

            depthmap = np.asarray(Image.open(depthpath))
            depthmap = depthmap.astype(np.float32) / 5000.0
            depthmap[depthmap > 10] = 0
            depthmap[depthmap < 1e-3] = 0

            rgb_image = imread_cv2(impath)
            rgb_image = cv2.resize(rgb_image, (depthmap.shape[1], depthmap.shape[0]))

            gt_file_path = osp.join(self.ROOT, scene_id, self.gt_file)
            # pose in format: [tx,ty,tz,qx,qy,qz,qw]
            with open(gt_file_path) as f:
                gt_file_txt = f.read().splitlines()

                pose_i = gt_file_txt[im_idx].split()

                _,tx,ty,tz,qx,qy,qz,qw = pose_i

                camera_pose = np.eye(4)
                r = R.from_quat([qx, qy, qz, qw])
                camera_pose[:3,:3] = r.as_matrix()
                camera_pose[0,3] = tx
                camera_pose[1,3] = ty
                camera_pose[2,3] = tz

            if resolution != (224, 224) or self.rebuttal:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
            else:
                rgb_image, depthmap, intrinsics = self._crop_resize_if_necessary(
                    rgb_image, depthmap, intrinsics_, resolution, rng=rng, info=impath
                )
                W, H = rgb_image.size
                cx = W // 2
                cy = H // 2
                l, t = cx - 112, cy - 112
                r, b = cx + 112, cy + 112
                crop_bbox = (l, t, r, b)
                rgb_image, depthmap, intrinsics = cropping.crop_image_depthmap(
                    rgb_image, depthmap, intrinsics, crop_bbox
                )

            # h1,w1,_ = rgb_image.shape
            # rgb_image = resize_cv2_image(rgb_image, 224*max(w1/h1, h1/w1))
            # depthmap = resize_cv2_image(depthmap, 224*max(w1/h1, h1/w1))

            # h,w,_ = rgb_image.shape

            # cx, cy = w // 2, h // 2
            # half = min(cx, cy)
            # rgb_image = rgb_image[cy-half:cy+half, cx-half:cx+half, :]
            # depthmap = depthmap[cy-half:cy+half, cx-half:cx+half]
            # intrinsics_[0,2] = rgb_image.shape[1]//2
            # intrinsics_[1,2] = rgb_image.shape[0]//2
            # rgb_image = PIL.Image.fromarray(rgb_image)

            views.append(
                dict(
                    img=rgb_image,
                    depthmap=depthmap,
                    camera_pose=camera_pose.astype(np.float32),
                    camera_intrinsics=intrinsics,
                    dataset="Tum",
                    label=osp.join(scene_id, str(im_idx)),
                    instance=impath,
                    camera_only=False,
                    is_metric=True,
                    sky_mask = depthmap < 0,
                )
            )
        return views
