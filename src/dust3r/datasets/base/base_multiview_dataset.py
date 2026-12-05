import PIL
import numpy as np
import torch
import random
import itertools
from dust3r.datasets.base.easy_dataset import EasyDataset
from dust3r.datasets.utils.transforms import ImgNorm, SeqColorJitter
from dust3r.utils.geometry import depthmap_to_absolute_camera_coordinates
import dust3r.datasets.utils.cropping as cropping
from dust3r.datasets.utils.corr import extract_correspondences_from_pts3d


PRIOR_CASE_TO_CODE = {
    "absent": 0,
    "clean": 1,
    "mild": 2,
    "strong": 3,
    "wrong": 4,
}

BAD_POSE_ROT_DEG = 15.0
BAD_POSE_TRANS_PCT = 0.25
BAD_POSE_JUMP_PROB = 0.005

BENCHMARK_CORE_WEIGHTED_CASES = (
    "rgb_all",
    "rgb_all",
    "rgb_all_bad_all",
    "rgb_all_bad_all",
    "rgb_depth",
    "rgb_poseintr",
    "no_rgb_all",
    "no_rgb_all",
    "no_rgb_depth",
    "no_rgb_depth",
    "lag",
)
BENCHMARK_CORE_LAG_TARGETS = ("depth", "poseintr", "both")


def get_ray_map(c2w1, c2w2, intrinsics, h, w):
    c2w = np.linalg.inv(c2w1) @ c2w2
    i, j = np.meshgrid(np.arange(w), np.arange(h), indexing="xy")
    grid = np.stack([i, j, np.ones_like(i)], axis=-1)
    ro = c2w[:3, 3]
    rd = np.linalg.inv(intrinsics) @ grid.reshape(-1, 3).T
    rd = (c2w @ np.vstack([rd, np.ones_like(rd[0])])).T[:, :3].reshape(h, w, 3)
    rd = rd / np.linalg.norm(rd, axis=-1, keepdims=True)
    ro = np.broadcast_to(ro, (h, w, 3))
    ray_map = np.concatenate([ro, rd], axis=-1)
    return ray_map


def apply_relative_pose_noise(pose_matrix, scene_scale, rot_noise_deg=5.0, trans_noise_pct=0.15, rng=np.random.default_rng()):
    """
    Args:
        pose_matrix: (4, 4) numpy array
        rot_noise_deg: Max rotation error in degrees
        trans_noise_pct: Max translation error as a percentage of the camera's 
                         position magnitude (0.15 = 15%)
    """
    # Ensure input is a copy to avoid side effects
    pose_matrix = pose_matrix.copy()

    # --- 1. Rotation Noise (Absolute) ---
    # Random axis
    axis = rng.standard_normal(3)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-6:
        axis = axis / axis_norm
    else:
        axis = np.array([1.0, 0.0, 0.0]) # Fallback

    # Random angle (radians)
    angle = (rng.random() * 2 - 1) * (rot_noise_deg * np.pi / 180.0)
    
    # Rodrigues formula
    K = np.array([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ])
    I = np.eye(3)
    R_noise = I + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

    # --- 2. Relative Translation Noise ---
    current_translation = pose_matrix[:3, 3]
    
    # Calculate scale (distance from origin) with epsilon safety
    scale = np.linalg.norm(current_translation) + 1e-6
    
    # Generate noise direction
    random_direction = rng.standard_normal(3)
    rand_norm = np.linalg.norm(random_direction)
    if rand_norm > 1e-6:
        random_direction = random_direction / rand_norm
    
    # Scale the noise magnitude by the SCENE SCALE
    # np.random.rand() gives [0, 1)
    # noise_magnitude = scale * trans_noise_pct * np.random.rand()
    noise_magnitude = scene_scale * trans_noise_pct * rng.random()

    
    t_noise = random_direction * noise_magnitude

    # --- 3. Apply to Pose ---
    T_noise = np.eye(4, dtype=np.float32)
    T_noise[:3, :3] = R_noise
    T_noise[:3, 3] = t_noise

    # Matrix multiplication in NumPy
    noisy_pose = T_noise @ pose_matrix 
    
    return noisy_pose


def axis_angle_rotation_matrix(axis, angle_rad):
    axis = np.asarray(axis, dtype=np.float64)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-6:
        axis = axis / axis_norm
    else:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    x, y, z = axis
    K = np.array([
        [0, -z, y],
        [z, 0, -x],
        [-y, x, 0],
    ], dtype=np.float64)
    I = np.eye(3, dtype=np.float64)
    return (I + np.sin(angle_rad) * K + (1 - np.cos(angle_rad)) * (K @ K)).astype(np.float32)


def build_pose_drift_transforms(num_views, scene_scale, rot_deg, trans_pct, mode, rng=np.random.default_rng()):
    transforms = np.broadcast_to(
        np.eye(4, dtype=np.float32),
        (int(num_views), 4, 4),
    ).copy()
    progress = np.zeros(int(num_views), dtype=np.float32)
    rot_degs = np.zeros(int(num_views), dtype=np.float32)
    trans_pcts = np.zeros(int(num_views), dtype=np.float32)

    if num_views <= 1 or (rot_deg <= 0.0 and trans_pct <= 0.0):
        return transforms, progress, rot_degs, trans_pcts

    if mode == "linear":
        progress = np.linspace(0.0, 1.0, int(num_views), dtype=np.float32)
    elif mode == "random_walk":
        step_weights = rng.random(int(num_views) - 1) + 1e-3
        progress[1:] = np.cumsum(step_weights) / np.sum(step_weights)
    else:
        raise ValueError(f"pose_drift_mode must be 'random_walk' or 'linear', got {mode!r}")

    rot_axis = rng.standard_normal(3)
    rot_sign = -1.0 if rng.random() < 0.5 else 1.0
    trans_dir = rng.standard_normal(3)
    trans_dir_norm = np.linalg.norm(trans_dir)
    if trans_dir_norm > 1e-6:
        trans_dir = trans_dir / trans_dir_norm
    else:
        trans_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    for view_idx, view_progress in enumerate(progress):
        rot_degs[view_idx] = np.float32(float(rot_deg) * float(view_progress))
        trans_pcts[view_idx] = np.float32(float(trans_pct) * float(view_progress))
        transforms[view_idx, :3, :3] = axis_angle_rotation_matrix(
            rot_axis,
            rot_sign * np.deg2rad(float(rot_degs[view_idx])),
        )
        transforms[view_idx, :3, 3] = (
            trans_dir * float(scene_scale) * float(trans_pcts[view_idx])
        ).astype(np.float32)

    transforms[0] = np.eye(4, dtype=np.float32)
    progress[0] = np.float32(0.0)
    rot_degs[0] = np.float32(0.0)
    trans_pcts[0] = np.float32(0.0)
    return transforms, progress, rot_degs, trans_pcts


def apply_pose_drift(pose_matrix, drift_transform):
    return drift_transform.astype(pose_matrix.dtype, copy=False) @ pose_matrix.copy()


def _parse_pose_drift_values(name, value):
    if isinstance(value, str):
        value = value.strip()
        if value[:1] in "[(" and value[-1:] in "])":
            value = value[1:-1]
        value = [part.strip() for part in value.split(",") if part.strip()]
    else:
        value = list(value)

    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values, got {value!r}")

    try:
        rot_deg, trans_pct = (float(value[0]), float(value[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} values must be finite nonnegative floats") from exc

    if (
        not np.isfinite(rot_deg)
        or not np.isfinite(trans_pct)
        or rot_deg < 0.0
        or trans_pct < 0.0
    ):
        raise ValueError(f"{name} values must be finite nonnegative floats")
    return (rot_deg, trans_pct)


def apply_depth_noise(depth_map, 
                      noise_scale=0.05, 
                      dropout_prob=0.1, 
                      outlier_prob=0.02,
                      rng=np.random.default_rng()):
    """
    Args:
        depth_map: (H, W) numpy array
        noise_scale: Standard deviation of Gaussian noise as % of depth value.
        dropout_prob: Probability of setting a pixel to 0.
        outlier_prob: Probability of setting a pixel to random noise.
    """
    # Create a copy so we don't corrupt the original ground truth
    noisy_depth = depth_map.copy()
    
    # Valid mask (assuming 0 is invalid/sky)
    valid_mask = noisy_depth > 0
    
    # --- 1. Relative Gaussian Noise ---
    if noise_scale > 0:
        # Generate standard normal noise
        noise = rng.standard_normal(noisy_depth.shape)
        # Scale by depth value (Error = z * scale * noise)
        noise = noise * noise_scale * noisy_depth
        noisy_depth[valid_mask] += noise[valid_mask]
    
    # --- 2. Random Dropout (Holes) ---
    if dropout_prob > 0:
        dropout_mask = rng.random(noisy_depth.shape) < dropout_prob
        # Only drop valid pixels
        mask_to_drop = valid_mask & dropout_mask
        noisy_depth[mask_to_drop] = 0.0
        
    # --- 3. Salt-and-Pepper Outliers ---
    if outlier_prob > 0:
        outlier_mask = rng.random(noisy_depth.shape) < outlier_prob
        
        min_d = np.min(noisy_depth)
        max_d = np.max(noisy_depth)
        
        # Generate random values in valid range
        random_outliers = rng.random(noisy_depth.shape) * (max_d - min_d) + min_d
        
        # Apply only to valid pixels that weren't dropped
        mask_final = valid_mask & outlier_mask & (noisy_depth > 0)
        noisy_depth[mask_final] = random_outliers[mask_final]

    # --- 4. Safety Cleanup ---
    # NumPy equivalent of torch.clamp is np.clip
    noisy_depth = np.clip(noisy_depth, a_min=0.0, a_max=None)
    
    return noisy_depth


def apply_joint_bad_pose(pose_matrix, view_idx, rng=np.random.default_rng()):
    """Match the pose corruption used by ``rgb_all_bad_all`` evaluation."""
    bad_pose = pose_matrix.copy()
    if view_idx == 0:
        return bad_pose

    axis = rng.standard_normal(3)
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-6:
        axis = axis / axis_norm
    else:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    angle_rad = rng.uniform(-BAD_POSE_ROT_DEG, BAD_POSE_ROT_DEG) * np.pi / 180.0
    rotation_noise = axis_angle_rotation_matrix(axis, angle_rad)

    translation = bad_pose[:3, 3]
    baseline = max(float(np.linalg.norm(translation)), 1e-3)
    direction = rng.standard_normal(3)
    direction_norm = np.linalg.norm(direction)
    if direction_norm > 1e-6:
        direction = direction / direction_norm
    else:
        direction = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    drift_magnitude = baseline * BAD_POSE_TRANS_PCT * rng.random()
    if rng.random() < BAD_POSE_JUMP_PROB:
        drift_magnitude += baseline * 0.75

    bad_pose[:3, :3] = rotation_noise.astype(bad_pose.dtype) @ bad_pose[:3, :3]
    bad_pose[:3, 3] = translation + (direction * drift_magnitude).astype(bad_pose.dtype)
    return bad_pose


def apply_joint_bad_depth(depth_map, rng=np.random.default_rng()):
    """Match the depth corruption used by ``rgb_all_bad_all`` evaluation."""
    bad_depth = depth_map.copy()
    valid = np.isfinite(bad_depth) & (bad_depth > 0)
    if not valid.any():
        return bad_depth

    bad_depth[valid] = bad_depth[valid] * 1.35 + 0.08
    noise = rng.standard_normal(bad_depth.shape) * 0.15 * np.maximum(bad_depth, 1e-3)
    bad_depth[valid] += noise[valid]

    dropout_mask = rng.random(bad_depth.shape) < 0.30
    bad_depth[valid & dropout_mask] = 0.0

    valid_after_dropout = np.isfinite(bad_depth) & (bad_depth > 0)
    if valid_after_dropout.any():
        min_depth = bad_depth[valid_after_dropout].min()
        max_depth = bad_depth[valid_after_dropout].max()
        random_depth = rng.random(bad_depth.shape) * (max_depth - min_depth) + min_depth
        outlier_mask = rng.random(bad_depth.shape) < 0.10
        # Intentionally use the original valid mask to match the evaluation
        # implementation, where an outlier can replace a dropped measurement.
        bad_depth[valid & outlier_mask] = random_depth[valid & outlier_mask]

    return np.clip(bad_depth, a_min=0.0, a_max=None)


def apply_depth_scale_bias(depth_map, scale):
    biased_depth = depth_map.copy()
    valid_mask = np.isfinite(biased_depth) & (biased_depth > 0)
    biased_depth[valid_mask] = biased_depth[valid_mask] * float(scale)
    return biased_depth


def _parse_depth_scale_bias_range(name, value):
    if isinstance(value, str):
        value = value.strip()
        if value[:1] in "[(" and value[-1:] in "])":
            value = value[1:-1]
        value = [part.strip() for part in value.split(",") if part.strip()]
    else:
        value = list(value)

    if len(value) != 2:
        raise ValueError(f"{name} must contain exactly two values, got {value!r}")

    try:
        min_value, max_value = (float(value[0]), float(value[1]))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} values must be finite positive floats") from exc

    if (
        not np.isfinite(min_value)
        or not np.isfinite(max_value)
        or min_value <= 0.0
        or max_value <= 0.0
    ):
        raise ValueError(f"{name} values must be finite positive floats")
    if min_value > max_value:
        raise ValueError(f"{name} min must be <= max")
    return (min_value, max_value)


def _keep_exact_valid_pixels(valid_mask, candidate_mask, target_count, rng):
    valid_flat = valid_mask.reshape(-1)
    candidate_flat = (candidate_mask & valid_mask).reshape(-1)
    keep_flat = np.zeros_like(valid_flat, dtype=bool)

    valid_indices = np.flatnonzero(valid_flat)
    candidate_indices = np.flatnonzero(candidate_flat)

    if candidate_indices.size >= target_count:
        chosen = rng.choice(candidate_indices, size=target_count, replace=False)
    else:
        remaining = np.setdiff1d(valid_indices, candidate_indices, assume_unique=True)
        needed = min(target_count - candidate_indices.size, remaining.size)
        if needed > 0:
            extra = rng.choice(remaining, size=needed, replace=False)
            chosen = np.concatenate([candidate_indices, extra])
        else:
            chosen = candidate_indices

    if chosen.size == 0 and valid_indices.size > 0:
        chosen = rng.choice(valid_indices, size=1, replace=False)

    keep_flat[chosen] = True
    return keep_flat.reshape(valid_mask.shape)


def apply_depth_sparsification(depth_map, keep_ratio, mode, rng=np.random.default_rng()):
    """
    Sparsify valid positive depth measurements while preserving invalid pixels.

    Args:
        depth_map: (H, W) numpy array.
        keep_ratio: Fraction of valid positive pixels to keep.
        mode: One of random_points, scanlines, block_holes.
    """
    sparse_depth = depth_map.copy()
    valid_mask = np.isfinite(sparse_depth) & (sparse_depth > 0)
    valid_count = int(valid_mask.sum())
    if valid_count == 0:
        return sparse_depth

    keep_ratio = float(np.clip(keep_ratio, 0.0, 1.0))
    target_count = max(1, int(round(valid_count * keep_ratio)))
    target_count = min(target_count, valid_count)

    height, width = sparse_depth.shape
    if mode == "random_points":
        candidate_mask = valid_mask
    elif mode == "scanlines":
        row_keep_prob = min(1.0, max(1.0 / max(height, 1), keep_ratio * 2.5))
        rows = rng.random(height) < row_keep_prob
        if not rows.any():
            rows[int(rng.integers(0, height))] = True
        candidate_mask = np.broadcast_to(rows[:, None], sparse_depth.shape)
        candidate_mask = candidate_mask & (rng.random(sparse_depth.shape) < 0.8)
    elif mode == "block_holes":
        candidate_mask = valid_mask.copy()
        num_holes = int(rng.integers(2, 7))
        for _ in range(num_holes):
            hole_h = int(rng.integers(max(1, height // 12), max(2, height // 3)))
            hole_w = int(rng.integers(max(1, width // 12), max(2, width // 3)))
            top = int(rng.integers(0, max(1, height - hole_h + 1)))
            left = int(rng.integers(0, max(1, width - hole_w + 1)))
            candidate_mask[top : top + hole_h, left : left + hole_w] = False
    else:
        raise ValueError(
            "depth sparsification mode must be one of "
            "'random_points', 'scanlines', or 'block_holes', "
            f"got {mode!r}"
        )

    keep_mask = _keep_exact_valid_pixels(valid_mask, candidate_mask, target_count, rng)
    sparse_depth[valid_mask & (~keep_mask)] = 0.0
    return sparse_depth


def apply_intrinsics_noise(K, img_h, img_w, 
                           focal_noise_pct=0.05, 
                           center_noise_pct=0.02,
                           rng=np.random.default_rng()):
    """
    Args:
        K: (3, 3) numpy array (Camera Intrinsics)
        img_h, img_w: Image dimensions (needed for relative center noise)
        focal_noise_pct: Variation in focal length (e.g., 0.05 = +/- 5%)
        center_noise_pct: Variation in principal point as % of image dimension (e.g., 0.02 = +/- 2% of width)
    """
    K_noisy = K.copy()
    
    # --- 1. Focal Length Noise (Relative) ---
    # Apply random scaling factor to fx and fy
    # We use log-normal noise so it's centered around 1.0 but never negative
    noise_scale_x = 1.0 + (rng.random() - 0.5) * 2 * focal_noise_pct
    noise_scale_y = 1.0 + (rng.random() - 0.5) * 2 * focal_noise_pct
    
    K_noisy[0, 0] *= noise_scale_x
    K_noisy[1, 1] *= noise_scale_y
    
    # --- 2. Principal Point Noise (Relative to Image Size) ---
    # Shift cx and cy by a percentage of the image width/height
    noise_cx = (rng.random() - 0.5) * 2 * (img_w * center_noise_pct)
    noise_cy = (rng.random() - 0.5) * 2 * (img_h * center_noise_pct)
    
    K_noisy[0, 2] += noise_cx
    K_noisy[1, 2] += noise_cy
    
    return K_noisy

class BaseMultiViewDataset(EasyDataset):
    """Define all basic options.

    Usage:
        class MyDataset (BaseMultiViewDataset):
            def _get_views(self, idx, rng):
                # overload here
                views = []
                views.append(dict(img=, ...))
                return views
    """

    def __init__(
        self,
        *,  # only keyword arguments
        num_views=None,
        split=None,
        resolution=None,  # square_size or (width, height) or list of [(width,height), ...]
        transform=ImgNorm,
        aug_crop=False,
        n_corres=0,
        nneg=0,
        seed=None,
        allow_repeat=False,
        seq_aug_crop=False,
        train_mode=True,
        modality_dropout_prob=0.0,
        structured_modality_prob=0.0,
        structured_modality_mode="none",
        prior_clean_prob=0.5,
        prior_mild_noise_prob=0.2,
        prior_strong_noise_prob=0.2,
        prior_wrong_prob=0.1,
        pose_drift_prob=0.0,
        pose_drift_mode="random_walk",
        pose_drift_mild=(2.0, 0.05),
        pose_drift_strong=(8.0, 0.15),
        pose_drift_wrong=(30.0, 0.50),
        depth_scale_bias_enabled=False,
        depth_scale_bias_mild=(0.95, 1.05),
        depth_scale_bias_strong=(0.80, 1.20),
        depth_scale_bias_wrong=(0.50, 1.50),
        depth_sparsify_prob=0.0,
        depth_sparsify_modes=("random_points", "scanlines", "block_holes"),
        depth_sparsify_keep_ratio_min=0.03,
        depth_sparsify_keep_ratio_max=0.25,
        prior_augmentation_enabled=True,
    ):
        assert num_views is not None, "undefined num_views"
        self.num_views = num_views
        self.split = split
        self._set_resolutions(resolution)

        self.n_corres = n_corres
        self.nneg = nneg
        assert (
            self.n_corres == "all"
            or isinstance(self.n_corres, int)
            or (
                isinstance(self.n_corres, list) and len(self.n_corres) == self.num_views
            )
        ), f"Error, n_corres should either be 'all', a single integer or a list of length {self.num_views}"
        assert (
            self.nneg == 0 or self.n_corres != "all"
        ), "nneg should be 0 if n_corres is all"

        self.is_seq_color_jitter = False
        if isinstance(transform, str):
            transform = eval(transform)
        if transform == SeqColorJitter:
            transform = SeqColorJitter()
            self.is_seq_color_jitter = True
        self.transform = transform

        self.aug_crop = aug_crop
        self.seed = seed
        self.allow_repeat = allow_repeat
        self.seq_aug_crop = seq_aug_crop

        self.train_mode = train_mode
        self.prior_augmentation_enabled = bool(prior_augmentation_enabled)
        self.modality_dropout_prob = modality_dropout_prob
        self.structured_modality_prob = float(structured_modality_prob)
        self.structured_modality_mode = structured_modality_mode
        if self.structured_modality_prob < 0.0 or self.structured_modality_prob > 1.0:
            raise ValueError(
                "structured_modality_prob must be in [0, 1], "
                f"got {self.structured_modality_prob}"
            )
        if self.structured_modality_mode not in (
            "none",
            "dense12",
            "no_rgb_all",
            "rgb_blocks_all_geometry",
            "benchmark_core",
        ):
            raise ValueError(
                "structured_modality_mode must be 'none', 'dense12', 'no_rgb_all', "
                "'rgb_blocks_all_geometry', or 'benchmark_core', "
                f"got {self.structured_modality_mode!r}"
            )
        self.pose_drift_prob = float(pose_drift_prob)
        if not 0.0 <= self.pose_drift_prob <= 1.0:
            raise ValueError(
                "pose_drift_prob must be in [0, 1], "
                f"got {self.pose_drift_prob}"
            )
        self.pose_drift_mode = str(pose_drift_mode)
        if self.pose_drift_mode not in ("random_walk", "linear"):
            raise ValueError(
                "pose_drift_mode must be 'random_walk' or 'linear', "
                f"got {self.pose_drift_mode!r}"
            )
        self.pose_drift_mild = _parse_pose_drift_values(
            "pose_drift_mild", pose_drift_mild
        )
        self.pose_drift_strong = _parse_pose_drift_values(
            "pose_drift_strong", pose_drift_strong
        )
        self.pose_drift_wrong = _parse_pose_drift_values(
            "pose_drift_wrong", pose_drift_wrong
        )
        self.depth_scale_bias_enabled = bool(depth_scale_bias_enabled)
        self.depth_scale_bias_mild = _parse_depth_scale_bias_range(
            "depth_scale_bias_mild", depth_scale_bias_mild
        )
        self.depth_scale_bias_strong = _parse_depth_scale_bias_range(
            "depth_scale_bias_strong", depth_scale_bias_strong
        )
        self.depth_scale_bias_wrong = _parse_depth_scale_bias_range(
            "depth_scale_bias_wrong", depth_scale_bias_wrong
        )
        self.depth_sparsify_prob = float(depth_sparsify_prob)
        if not 0.0 <= self.depth_sparsify_prob <= 1.0:
            raise ValueError(
                "depth_sparsify_prob must be in [0, 1], "
                f"got {self.depth_sparsify_prob}"
            )
        if isinstance(depth_sparsify_modes, str):
            depth_sparsify_modes = depth_sparsify_modes.strip()
            if depth_sparsify_modes[:1] in "[(" and depth_sparsify_modes[-1:] in "])":
                depth_sparsify_modes = depth_sparsify_modes[1:-1]
            depth_sparsify_modes = [
                mode.strip().strip("'\"")
                for mode in depth_sparsify_modes.split(",")
                if mode.strip()
            ]
        else:
            depth_sparsify_modes = list(depth_sparsify_modes)
        valid_depth_sparsify_modes = ("random_points", "scanlines", "block_holes")
        unknown_modes = sorted(set(depth_sparsify_modes) - set(valid_depth_sparsify_modes))
        if unknown_modes:
            raise ValueError(
                f"Unknown depth_sparsify_modes: {unknown_modes}. "
                f"Valid modes: {valid_depth_sparsify_modes}"
            )
        if not depth_sparsify_modes:
            raise ValueError("depth_sparsify_modes must contain at least one mode")
        self.depth_sparsify_modes = tuple(depth_sparsify_modes)
        self.depth_sparsify_keep_ratio_min = float(depth_sparsify_keep_ratio_min)
        self.depth_sparsify_keep_ratio_max = float(depth_sparsify_keep_ratio_max)
        if not 0.0 <= self.depth_sparsify_keep_ratio_min <= 1.0:
            raise ValueError(
                "depth_sparsify_keep_ratio_min must be in [0, 1], "
                f"got {self.depth_sparsify_keep_ratio_min}"
            )
        if not 0.0 <= self.depth_sparsify_keep_ratio_max <= 1.0:
            raise ValueError(
                "depth_sparsify_keep_ratio_max must be in [0, 1], "
                f"got {self.depth_sparsify_keep_ratio_max}"
            )
        if self.depth_sparsify_keep_ratio_min > self.depth_sparsify_keep_ratio_max:
            raise ValueError(
                "depth_sparsify_keep_ratio_min must be <= "
                "depth_sparsify_keep_ratio_max"
            )
        self.prior_case_probs = np.array(
            [prior_clean_prob, prior_mild_noise_prob, prior_strong_noise_prob, prior_wrong_prob],
            dtype=np.float64,
        )
        prior_case_sum = self.prior_case_probs.sum()
        if prior_case_sum <= 0:
            self.prior_case_probs = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        else:
            self.prior_case_probs = self.prior_case_probs / prior_case_sum

        print(f"self.train_mode: {self.train_mode}")

    def __len__(self):
        return len(self.scenes)

    @staticmethod
    def efficient_random_intervals(
        start,
        num_elements,
        interval_range,
        fixed_interval_prob=0.8,
        weights=None,
        seed=42,
    ):
        if random.random() < fixed_interval_prob:
            intervals = random.choices(interval_range, weights=weights) * (
                num_elements - 1
            )
        else:
            intervals = [
                random.choices(interval_range, weights=weights)[0]
                for _ in range(num_elements - 1)
            ]
        return list(itertools.accumulate([start] + intervals))

    def sample_based_on_timestamps(self, i, timestamps, num_views, interval=1):
        time_diffs = np.abs(timestamps - timestamps[i])
        ids_candidate = np.where(time_diffs < interval)[0]
        ids_candidate = np.sort(ids_candidate)
        if (self.allow_repeat and len(ids_candidate) < num_views // 3) or (
            len(ids_candidate) < num_views
        ):
            return []
        ids_sel_list = []
        ids_candidate_left = ids_candidate.copy()
        while len(ids_candidate_left) >= num_views:
            ids_sel = np.random.choice(ids_candidate_left, num_views, replace=False)
            ids_sel_list.append(sorted(ids_sel))
            ids_candidate_left = np.setdiff1d(ids_candidate_left, ids_sel)

        if len(ids_candidate_left) > 0 and len(ids_candidate) >= num_views:
            ids_sel = np.concatenate(
                [
                    ids_candidate_left,
                    np.random.choice(
                        np.setdiff1d(ids_candidate, ids_candidate_left),
                        num_views - len(ids_candidate_left),
                        replace=False,
                    ),
                ]
            )
            ids_sel_list.append(sorted(ids_sel))

        if self.allow_repeat:
            ids_sel_list.append(
                sorted(np.random.choice(ids_candidate, num_views, replace=True))
            )

        # add sequences with fixed intervals (all possible intervals)
        pos_i = np.where(ids_candidate == i)[0][0]
        curr_interval = 1
        stop = len(ids_candidate) < num_views
        while not stop:
            pos_sel = [pos_i]
            count = 0
            while len(pos_sel) < num_views:
                if count % 2 == 0:
                    curr_pos_i = pos_sel[-1] + curr_interval
                    if curr_pos_i >= len(ids_candidate):
                        stop = True
                        break
                    pos_sel.append(curr_pos_i)
                else:
                    curr_pos_i = pos_sel[0] - curr_interval
                    if curr_pos_i < 0:
                        stop = True
                        break
                    pos_sel.insert(0, curr_pos_i)
                count += 1
            if not stop and len(pos_sel) == num_views:
                ids_sel = sorted([ids_candidate[pos] for pos in pos_sel])
                if ids_sel not in ids_sel_list:
                    ids_sel_list.append(ids_sel)
            curr_interval += 1
        return ids_sel_list

    @staticmethod
    def blockwise_shuffle(x, rng, block_shuffle):
        if block_shuffle is None:
            return rng.permutation(x).tolist()
        else:
            assert block_shuffle > 0
            blocks = [x[i : i + block_shuffle] for i in range(0, len(x), block_shuffle)]
            shuffled_blocks = [rng.permutation(block).tolist() for block in blocks]
            shuffled_list = [item for block in shuffled_blocks for item in block]
            return shuffled_list

    def get_seq_from_start_id(
        self,
        num_views,
        id_ref,
        ids_all,
        rng,
        min_interval=1,
        max_interval=25,
        video_prob=0.5,
        fix_interval_prob=0.5,
        block_shuffle=None,
    ):
        """
        args:
            num_views: number of views to return
            id_ref: the reference id (first id)
            ids_all: all the ids
            rng: random number generator
            max_interval: maximum interval between two views
        returns:
            pos: list of positions of the views in ids_all, i.e., index for ids_all
            is_video: True if the views are consecutive
        """
        assert min_interval > 0, f"min_interval should be > 0, got {min_interval}"
        assert (
            min_interval <= max_interval
        ), f"min_interval should be <= max_interval, got {min_interval} and {max_interval}"
        assert id_ref in ids_all
        pos_ref = ids_all.index(id_ref)
        all_possible_pos = np.arange(pos_ref, len(ids_all))

        remaining_sum = len(ids_all) - 1 - pos_ref

        if remaining_sum >= num_views - 1:
            if remaining_sum == num_views - 1:
                assert ids_all[-num_views] == id_ref
                return [pos_ref + i for i in range(num_views)], True
            max_interval = min(max_interval, 2 * remaining_sum // (num_views - 1))
            intervals = [
                rng.choice(range(min_interval, max_interval + 1))
                for _ in range(num_views - 1)
            ]

            # if video or collection
            if rng.random() < video_prob:
                # if fixed interval or random
                if rng.random() < fix_interval_prob:
                    # regular interval
                    fixed_interval = rng.choice(
                        range(
                            1,
                            min(remaining_sum // (num_views - 1) + 1, max_interval + 1),
                        )
                    )
                    intervals = [fixed_interval for _ in range(num_views - 1)]
                is_video = True
            else:
                is_video = False

            pos = list(itertools.accumulate([pos_ref] + intervals))
            pos = [p for p in pos if p < len(ids_all)]
            pos_candidates = [p for p in all_possible_pos if p not in pos]
            pos = (
                pos
                + rng.choice(
                    pos_candidates, num_views - len(pos), replace=False
                ).tolist()
            )

            pos = (
                sorted(pos)
                if is_video
                else self.blockwise_shuffle(pos, rng, block_shuffle)
            )
        else:
            # assert self.allow_repeat
            uniq_num = remaining_sum
            new_pos_ref = rng.choice(np.arange(pos_ref + 1))
            new_remaining_sum = len(ids_all) - 1 - new_pos_ref
            new_max_interval = min(max_interval, new_remaining_sum // (uniq_num - 1))
            new_intervals = [
                rng.choice(range(1, new_max_interval + 1)) for _ in range(uniq_num - 1)
            ]

            revisit_random = rng.random()
            video_random = rng.random()

            if rng.random() < fix_interval_prob and video_random < video_prob:
                # regular interval
                fixed_interval = rng.choice(range(1, new_max_interval + 1))
                new_intervals = [fixed_interval for _ in range(uniq_num - 1)]
            pos = list(itertools.accumulate([new_pos_ref] + new_intervals))

            is_video = False
            if revisit_random < 0.5 or video_prob == 1.0:  # revisit, video / collection
                is_video = video_random < video_prob
                pos = (
                    self.blockwise_shuffle(pos, rng, block_shuffle)
                    if not is_video
                    else pos
                )
                num_full_repeat = num_views // uniq_num
                pos = (
                    pos * num_full_repeat
                    + pos[: num_views - len(pos) * num_full_repeat]
                )
            elif revisit_random < 0.9:  # random
                pos = rng.choice(pos, num_views, replace=True)
            else:  # ordered
                pos = sorted(rng.choice(pos, num_views, replace=True))
        assert len(pos) == num_views
        return pos, is_video

    def get_img_and_ray_masks(self, is_metric, v, rng, p=[0.8, 0.15, 0.05]):
        # generate img mask and raymap mask
        if v == 0 or (not is_metric):
            img_mask = True
            raymap_mask = False
        else:
            rand_val = rng.random()
            if rand_val < p[0]:
                img_mask = True
                raymap_mask = False
            elif rand_val < p[0] + p[1]:
                img_mask = False
                raymap_mask = True
            else:
                img_mask = True
                raymap_mask = True
        return img_mask, raymap_mask
    

    def get_pose_intr_depth_masks(self):
        if not getattr(self, "train_mode", True):
            return [True, True, True]
        p_drop = getattr(self, "modality_dropout_prob", 0.0)
        return [bool(self._rng.random() >= p_drop) for _ in range(3)]
        
        prob_nothing = 0.2

        ALL_MASKS = [
            [False, False, False],  # empty p = 0.2
            [True, False, False],  # pose p =0.11 for all the rest
            [False, True, False],  # intr
            [False, False, True],  # depth
            [True, True, False],  # pose+intr
            [True, False, True],  # pose+depth
            [False, True, True],  # intr+depth
            [True, True, True],  # pose+intr+depth
        ]

        # ALL_MASKS = [
        #     [False, False, False],  # empty p = 0.2
        #     # [True, False, False],  # pose p =0.11 for all the rest
        #     # [False, True, False],  # intr
        #     [False, False, True],  # depth
        #     [True, True, False],  # pose+intr
        #     # [True, False, True],  # pose+depth
        #     # [False, True, True],  # intr+depth
        #     [True, True, True],  # pose+intr+depth
        # ]

        n_masks = len(ALL_MASKS)

        probs = torch.cat([
            torch.tensor([prob_nothing]),
            torch.full((n_masks-1,), (1-prob_nothing)/(n_masks-1))
        ])

        

        idx = torch.multinomial(probs, num_samples=1).item()
        return ALL_MASKS[idx]

    def _sample_rgb_block_sequence(self, num_views):
        if num_views <= 0:
            return []

        sequence = []
        current = bool(self._rng.integers(0, 2))
        while len(sequence) < num_views:
            run_length = int(self._rng.integers(2, 6))
            sequence.extend([current] * run_length)
            current = not current
        sequence = sequence[:num_views]

        if num_views >= 2 and all(value == sequence[0] for value in sequence):
            sequence[-1] = not sequence[0]

        return sequence

    def _make_benchmark_core_mode(
        self, case, num_views, *, lag_target=None, lag=0
    ):
        num_views = int(num_views)
        img_avail = np.ones(num_views, dtype=np.bool_)
        pose_avail = np.ones(num_views, dtype=np.bool_)
        intr_avail = np.ones(num_views, dtype=np.bool_)
        depth_avail = np.ones(num_views, dtype=np.bool_)

        if case == "rgb_depth":
            pose_avail[:] = False
            intr_avail[:] = False
        elif case == "rgb_poseintr":
            depth_avail[:] = False
        elif case == "no_rgb_all":
            img_avail[:] = False
        elif case == "no_rgb_depth":
            img_avail[:] = False
            pose_avail[:] = False
            intr_avail[:] = False
        elif lag_target is not None:
            if lag_target in ("poseintr", "both"):
                pose_avail[:lag] = False
                intr_avail[:lag] = False
            if lag_target in ("depth", "both"):
                depth_avail[:lag] = False

        return {
            "family": "benchmark_core",
            "case": case,
            "img_avail": img_avail,
            "pose_avail": pose_avail,
            "intr_avail": intr_avail,
            "depth_avail": depth_avail,
            "lag_target": lag_target,
            "lag": int(lag),
        }

    def _sample_structured_modality_mode(self, num_views=None):
        if (
            (not getattr(self, "train_mode", True))
            or self.structured_modality_mode == "none"
            or self.structured_modality_prob <= 0.0
            or self._rng.random() >= self.structured_modality_prob
        ):
            return None

        if self.structured_modality_mode == "no_rgb_all":
            return ("no_rgb_all", False, True, True, True)

        if self.structured_modality_mode == "rgb_blocks_all_geometry":
            if num_views is None:
                num_views = self.num_views
            return (
                "rgb_blocks_all_geometry",
                self._sample_rgb_block_sequence(int(num_views)),
                True,
                True,
                True,
            )

        if self.structured_modality_mode == "benchmark_core":
            if num_views is None:
                num_views = self.num_views
            num_views = int(num_views)
            case = str(self._rng.choice(BENCHMARK_CORE_WEIGHTED_CASES))
            lag_target = None
            lag = 0
            if case == "lag":
                lag_target = str(self._rng.choice(BENCHMARK_CORE_LAG_TARGETS))
                lag = int(self._rng.integers(1, 3))
                case = f"lag_{lag_target}_{lag}"
            return self._make_benchmark_core_mode(
                case,
                num_views,
                lag_target=lag_target,
                lag=lag,
            )

        if self.structured_modality_mode != "dense12":
            raise ValueError(f"unsupported structured_modality_mode={self.structured_modality_mode!r}")

        modes = (
            ("rgb_only", True, False, False, False),
            ("rgb_pose", True, True, False, False),
            ("rgb_intr", True, False, True, False),
            ("rgb_pose_intr", True, True, True, False),
            ("rgb_depth", True, False, False, True),
            ("rgb_pose_depth", True, True, False, True),
            ("rgb_intr_depth", True, False, True, True),
            ("rgb_all", True, True, True, True),
            ("no_rgb_depth", False, False, False, True),
            ("no_rgb_pose_depth", False, True, False, True),
            ("no_rgb_intr_depth", False, False, True, True),
            ("no_rgb_all", False, True, True, True),
        )
        return modes[int(self._rng.integers(0, len(modes)))]

    def _sample_prior_case(self, present, view_idx):
        if (
            not present
            or not getattr(self, "train_mode", True)
            or view_idx == 0
            or not self.prior_augmentation_enabled
        ):
            return "clean"
        return self._rng.choice(
            ["clean", "mild", "strong", "wrong"],
            p=self.prior_case_probs,
        )

    @staticmethod
    def _pose_noise_kwargs(case):
        if case == "mild":
            return dict(trans_noise_pct=0.05, rot_noise_deg=2.0)
        if case == "strong":
            return dict(trans_noise_pct=0.15, rot_noise_deg=8.0)
        if case == "wrong":
            return dict(trans_noise_pct=0.5, rot_noise_deg=30.0)
        return None

    @staticmethod
    def _intrinsics_noise_kwargs(case):
        if case == "mild":
            return dict(focal_noise_pct=0.03, center_noise_pct=0.01)
        if case == "strong":
            return dict(focal_noise_pct=0.12, center_noise_pct=0.05)
        if case == "wrong":
            return dict(focal_noise_pct=0.35, center_noise_pct=0.15)
        return None

    @staticmethod
    def _depth_noise_kwargs(case):
        if case == "mild":
            return dict(noise_scale=0.03, dropout_prob=0.05, outlier_prob=0.01)
        if case == "strong":
            return dict(noise_scale=0.12, dropout_prob=0.2, outlier_prob=0.05)
        if case == "wrong":
            return dict(noise_scale=0.4, dropout_prob=0.35, outlier_prob=0.15)
        return None

    def _pose_drift_values(self, case):
        if case == "mild":
            return self.pose_drift_mild
        if case == "strong":
            return self.pose_drift_strong
        if case == "wrong":
            return self.pose_drift_wrong
        return None

    def _depth_scale_bias_range(self, case):
        if case == "mild":
            return self.depth_scale_bias_mild
        if case == "strong":
            return self.depth_scale_bias_strong
        if case == "wrong":
            return self.depth_scale_bias_wrong
        return None



    def get_stats(self):
        return f"{len(self)} groups of views"

    def __repr__(self):
        resolutions_str = "[" + ";".join(f"{w}x{h}" for w, h in self._resolutions) + "]"
        return (
            f"""{type(self).__name__}({self.get_stats()},
            {self.num_views=},
            {self.split=},
            {self.seed=},
            resolutions={resolutions_str},
            {self.transform=})""".replace(
                "self.", ""
            )
            .replace("\n", "")
            .replace("   ", "")
        )

    def _get_views(self, idx, resolution, rng, num_views):
        raise NotImplementedError()

    def __getitem__(self, idx):
        if isinstance(idx, (tuple, list, np.ndarray)):
            # the idx is specifying the aspect-ratio
            idx, ar_idx, nview = idx
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0
            nview = self.num_views

        assert nview >= 1 and nview <= self.num_views
        
        # Set-up the RNG
        if self.seed:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, "_rng"):
            seed = torch.randint(0, 2**32, (1,)).item()
            self._rng = np.random.default_rng(seed=seed)

        if self.aug_crop > 1 and getattr(self, "seq_aug_crop", False):
            self.delta_target_resolution = self._rng.integers(0, self.aug_crop)

        # Fetch the raw views
        resolution = self._resolutions[ar_idx] 
        views = self._get_views(idx, resolution, self._rng, nview)
        assert len(views) == nview

        # ====================================================================
        # STAGE 1: UPFRONT SHIFT (MAKE ALL POSES RELATIVE TO VIEW 0)
        # ====================================================================
        if "camera_pose" not in views[0]:
            views[0]["camera_pose"] = np.eye(4, dtype=np.float32) 
            
        world_to_view0 = np.linalg.inv(views[0]["camera_pose"].copy())

        for view in views:
            if "camera_pose" in view:
                # Transform pose: (World -> View0) * (Camera -> World) = Camera -> View0
                view["camera_pose"] = world_to_view0 @ view["camera_pose"]
                
        # Now View 0 is officially the Identity matrix
        first_view_camera_pose = np.eye(4, dtype=np.float32)
        views[0]["camera_pose"] = first_view_camera_pose

        # ====================================================================
        # STAGE 2: MODALITY AVAILABILITY SAMPLING
        # ====================================================================
        p_drop = getattr(self, "modality_dropout_prob", 0.0)
        structured_mode = self._sample_structured_modality_mode(nview)
        benchmark_core_mode = (
            structured_mode
            if isinstance(structured_mode, dict)
            and structured_mode.get("family") == "benchmark_core"
            else None
        )
        benchmark_core_case = (
            benchmark_core_mode["case"] if benchmark_core_mode is not None else None
        )
        augment_priors = self.prior_augmentation_enabled
        joint_bad_all = augment_priors and benchmark_core_case == "rgb_all_bad_all"
        lag_target = (
            benchmark_core_mode["lag_target"]
            if benchmark_core_mode is not None and augment_priors
            else None
        )
        lag = benchmark_core_mode["lag"] if benchmark_core_mode is not None else 0

        if getattr(self, "train_mode", True):
            if structured_mode is None:
                # Independent prior drops (e.g., 20% chance to drop EACH individually).
                img_avail_sequence = None
                pose_avail = bool(self._rng.random() >= p_drop)
                intr_avail = bool(self._rng.random() >= p_drop)
                depth_avail = bool(self._rng.random() >= p_drop)
                pose_avail_sequence = np.full(nview, pose_avail, dtype=np.bool_)
                intr_avail_sequence = np.full(nview, intr_avail, dtype=np.bool_)
                depth_avail_sequence = np.full(nview, depth_avail, dtype=np.bool_)
            elif benchmark_core_mode is not None:
                img_avail_sequence = benchmark_core_mode["img_avail"]
                pose_avail_sequence = benchmark_core_mode["pose_avail"]
                intr_avail_sequence = benchmark_core_mode["intr_avail"]
                depth_avail_sequence = benchmark_core_mode["depth_avail"]
            else:
                _, img_avail_sequence, pose_avail, intr_avail, depth_avail = structured_mode
                pose_avail_sequence = np.full(nview, pose_avail, dtype=np.bool_)
                intr_avail_sequence = np.full(nview, intr_avail, dtype=np.bool_)
                depth_avail_sequence = np.full(nview, depth_avail, dtype=np.bool_)
        else:
            # Inference Mode: use all decoder priors by default.
            img_avail_sequence = None
            pose_avail_sequence = np.ones(nview, dtype=np.bool_)
            intr_avail_sequence = np.ones(nview, dtype=np.bool_)
            depth_avail_sequence = np.ones(nview, dtype=np.bool_)


        # ====================================================================
        # STAGE 3: COMPUTE METRIC POSE-NOISE SCALE
        # ====================================================================
        # GT poses/depths stay in metric scale. This value is used only to make
        # synthetic translation noise proportional to the sequence baseline.
        pose_noise_scale = 1.0
        translations = [
            v["camera_pose"][:3, 3]
            for v in views
            if "camera_pose" in v
        ]
        if translations:
            dists = np.linalg.norm(np.stack(translations), axis=1)
            pose_noise_scale = float(np.max(dists))
            if pose_noise_scale < 1e-5:
                pose_noise_scale = 1.0

        pose_avail_for_drift = bool(pose_avail_sequence[0])
        pose_drift_case = "absent" if not pose_avail_for_drift else "clean"
        pose_drift_mode = "none"
        pose_drift_transforms = np.broadcast_to(
            np.eye(4, dtype=np.float32),
            (nview, 4, 4),
        ).copy()
        pose_drift_progress = np.zeros(nview, dtype=np.float32)
        pose_drift_rot_degs = np.zeros(nview, dtype=np.float32)
        pose_drift_trans_pcts = np.zeros(nview, dtype=np.float32)
        if (
            getattr(self, "train_mode", True)
            and augment_priors
            and benchmark_core_mode is None
            and pose_avail_for_drift
            and self.pose_drift_prob > 0.0
            and self._rng.random() < self.pose_drift_prob
        ):
            pose_drift_case = self._rng.choice(
                ["clean", "mild", "strong", "wrong"],
                p=self.prior_case_probs,
            )
            pose_drift_values = self._pose_drift_values(pose_drift_case)
            if pose_drift_values is not None:
                pose_drift_mode = self.pose_drift_mode
                pose_drift_transforms, pose_drift_progress, pose_drift_rot_degs, pose_drift_trans_pcts = (
                    build_pose_drift_transforms(
                        nview,
                        scene_scale=pose_noise_scale,
                        rot_deg=pose_drift_values[0],
                        trans_pct=pose_drift_values[1],
                        mode=self.pose_drift_mode,
                        rng=self._rng,
                    )
                )
            

        # ====================================================================
        # STAGE 4: THE SINGLE PASS (NOISE AND PROJECT IN METRIC SPACE)
        # ====================================================================
        transform = SeqColorJitter() if getattr(self, "is_seq_color_jitter", False) else self.transform
        is_clean_sample = self._rng.random() < 0.5
        first_view_camera_pose_noised = first_view_camera_pose.copy()

        for view_idx, view in enumerate(views):
            view["idx"] = (idx, ar_idx, view_idx)
            view["img"] = transform(view["img"])
            height, width = view["img"].shape[-2:]
            view["true_shape"] = np.int32((height, width))
            
            # 4A. Assign modality presence.
            pose_avail = bool(pose_avail_sequence[view_idx])
            intr_avail = bool(intr_avail_sequence[view_idx])
            depth_avail = bool(depth_avail_sequence[view_idx])
            original_img_mask = bool(view.get("img_mask", True))
            if structured_mode is not None:
                if isinstance(img_avail_sequence, (list, tuple, np.ndarray)):
                    final_img_mask = bool(img_avail_sequence[view_idx])
                else:
                    final_img_mask = bool(img_avail_sequence)
            else:
                img_avail = True
                if getattr(self, "train_mode", True):
                    img_avail = self._rng.random() >= p_drop

                final_img_mask = original_img_mask and img_avail
            if not final_img_mask and not (pose_avail or intr_avail or depth_avail):
                final_img_mask = True

            view["img_mask"] = bool(final_img_mask)
            view["pose_present"] = bool(pose_avail)
            view["intrinsics_present"] = bool(intr_avail)
            view["depth_present"] = bool(depth_avail)

            if "depthmap" in view:
                view["sky_mask"] = view["depthmap"] < 0
                
            # 4B. Initialize noised copies from metric-scale clean data.
            view["camera_pose_noised"] = view["camera_pose"].copy()
            view["camera_intrinsics_noised"] = view["camera_intrinsics"].copy()
            if "depthmap" in view:
                view["depthmap_noised"] = view["depthmap"].copy()
            view["pose_drifted"] = False
            view_pose_drift_case = (
                "clean" if benchmark_core_mode is not None else pose_drift_case
            )
            view["pose_drift_case"] = np.int64(
                PRIOR_CASE_TO_CODE[view_pose_drift_case]
                if pose_avail
                else PRIOR_CASE_TO_CODE["absent"]
            )
            view["pose_drift_mode"] = pose_drift_mode
            view["pose_drift_progress"] = np.float32(pose_drift_progress[view_idx])
            view["pose_drift_rot_deg"] = np.float32(pose_drift_rot_degs[view_idx])
            view["pose_drift_trans_pct"] = np.float32(pose_drift_trans_pcts[view_idx])
            view["depth_scale_biased"] = False
            view["depth_scale_bias"] = np.float32(1.0)
            view["depth_sparsified"] = False
            view["depth_sparsify_mode"] = "none"
            view["depth_sparsify_keep_ratio"] = np.float32(1.0 if depth_avail else 0.0)
            view["joint_bad_all"] = bool(joint_bad_all)

            if not augment_priors:
                pose_case = intr_case = depth_case = "clean"
            elif joint_bad_all:
                pose_case = "clean" if view_idx == 0 else "wrong"
                intr_case = "wrong"
                depth_case = "wrong" if "depthmap_noised" in view else "clean"
            elif benchmark_core_mode is not None:
                pose_case = "clean"
                intr_case = "clean"
                depth_case = "clean"
            else:
                pose_case = self._sample_prior_case(pose_avail, view_idx)
                intr_case = self._sample_prior_case(intr_avail, view_idx)
                depth_case = self._sample_prior_case(depth_avail and ("depthmap_noised" in view), view_idx)
            view["pose_prior_case"] = np.int64(
                PRIOR_CASE_TO_CODE[pose_case] if pose_avail else PRIOR_CASE_TO_CODE["absent"]
            )
            view["intrinsics_prior_case"] = np.int64(
                PRIOR_CASE_TO_CODE[intr_case] if intr_avail else PRIOR_CASE_TO_CODE["absent"]
            )
            view["depth_prior_case"] = np.int64(
                PRIOR_CASE_TO_CODE[depth_case]
                if depth_avail and ("depthmap_noised" in view)
                else PRIOR_CASE_TO_CODE["absent"]
            )

            if joint_bad_all:
                view["camera_pose_noised"] = apply_joint_bad_pose(
                    view["camera_pose_noised"], view_idx, rng=self._rng
                )
                view["camera_intrinsics_noised"] = apply_intrinsics_noise(
                    view["camera_intrinsics_noised"],
                    height,
                    width,
                    focal_noise_pct=0.20,
                    center_noise_pct=0.08,
                    rng=self._rng,
                )
                if "depthmap_noised" in view:
                    view["depthmap_noised"] = apply_joint_bad_depth(
                        view["depthmap_noised"], rng=self._rng
                    )

            if lag_target is not None and view_idx >= lag:
                source_idx = view_idx - lag
                source_view = views[source_idx]
                if lag_target in ("poseintr", "both"):
                    view["camera_pose_noised"] = source_view["camera_pose"].copy()
                    view["camera_intrinsics_noised"] = source_view[
                        "camera_intrinsics"
                    ].copy()
                if lag_target in ("depth", "both") and "depthmap" in source_view:
                    view["depthmap_noised"] = source_view["depthmap"].copy()

            if benchmark_core_mode is None and pose_avail and pose_drift_mode != "none" and view_idx > 0:
                view["camera_pose_noised"] = apply_pose_drift(
                    view["camera_pose_noised"],
                    pose_drift_transforms[view_idx],
                )
                view["pose_drifted"] = True

            pose_noise_kwargs = self._pose_noise_kwargs(pose_case)
            if benchmark_core_mode is None and pose_avail and pose_noise_kwargs is not None:
                view["camera_pose_noised"] = apply_relative_pose_noise(
                    view["camera_pose_noised"],
                    scene_scale=pose_noise_scale,
                    **pose_noise_kwargs,
                    rng=self._rng,
                )

            intr_noise_kwargs = self._intrinsics_noise_kwargs(intr_case)
            if benchmark_core_mode is None and intr_avail and intr_noise_kwargs is not None:
                view["camera_intrinsics_noised"] = apply_intrinsics_noise(
                    view["camera_intrinsics_noised"],
                    height,
                    width,
                    **intr_noise_kwargs,
                    rng=self._rng,
                )

            depth_scale_bias_range = self._depth_scale_bias_range(depth_case)
            if (
                getattr(self, "train_mode", True)
                and augment_priors
                and benchmark_core_mode is None
                and depth_avail
                and "depthmap_noised" in view
                and self.depth_scale_bias_enabled
                and depth_scale_bias_range is not None
            ):
                depth_scale_bias = float(self._rng.uniform(*depth_scale_bias_range))
                view["depthmap_noised"] = apply_depth_scale_bias(
                    view["depthmap_noised"],
                    depth_scale_bias,
                )
                view["depth_scale_biased"] = True
                view["depth_scale_bias"] = np.float32(depth_scale_bias)

            depth_noise_kwargs = self._depth_noise_kwargs(depth_case)
            if benchmark_core_mode is None and depth_avail and depth_noise_kwargs is not None:
                view["depthmap_noised"] = apply_depth_noise(
                    view["depthmap_noised"],
                    **depth_noise_kwargs,
                    rng=self._rng,
                )

            if (
                getattr(self, "train_mode", True)
                and augment_priors
                and benchmark_core_mode is None
                and depth_avail
                and "depthmap_noised" in view
                and self.depth_sparsify_prob > 0.0
                and self._rng.random() < self.depth_sparsify_prob
            ):
                valid_before = np.isfinite(view["depthmap_noised"]) & (view["depthmap_noised"] > 0)
                valid_before_count = int(valid_before.sum())
                if valid_before_count > 0:
                    sparsify_mode = str(self._rng.choice(self.depth_sparsify_modes))
                    keep_ratio = float(
                        self._rng.uniform(
                            self.depth_sparsify_keep_ratio_min,
                            self.depth_sparsify_keep_ratio_max,
                        )
                    )
                    view["depthmap_noised"] = apply_depth_sparsification(
                        view["depthmap_noised"],
                        keep_ratio=keep_ratio,
                        mode=sparsify_mode,
                        rng=self._rng,
                    )
                    valid_after = np.isfinite(view["depthmap_noised"]) & (view["depthmap_noised"] > 0)
                    view["depth_sparsified"] = True
                    view["depth_sparsify_mode"] = sparsify_mode
                    view["depth_sparsify_keep_ratio"] = np.float32(
                        float(valid_after.sum()) / max(valid_before_count, 1)
                    )

            # Update the View 0 anchor in case View 0 got modified (it shouldn't, but for safety)
            if view_idx == 0:
                first_view_camera_pose_noised = view["camera_pose_noised"]

            # 4E. Generate Geometry (Computed ONLY ONCE using the correctly scaled data)
            # Clean Ray Map (For Ground Truth/Loss if needed)
            view["ray_map"] = get_ray_map(
                first_view_camera_pose, view["camera_pose"], 
                view["camera_intrinsics"], height, width
            ).astype(np.float32)
            
            # Noised Ray Map (The actual input the network sees)
            view["ray_map_noised"] = get_ray_map(
                first_view_camera_pose_noised, view["camera_pose_noised"],
                view["camera_intrinsics_noised"], height, width
            ).astype(np.float32)

            # Clean 3D Points (Generated automatically in View 0 coordinates and scaled)
            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)
            view["pts3d"] = pts3d
            view["valid_mask"] = valid_mask & np.isfinite(pts3d).all(axis=-1)

            # 4F. Safety Type Checks
            for key in ["camera_pose", "depthmap", "ray_map", "pts3d"]:
                if key in view:
                    res, err_msg = is_good_type(key, view[key])
                    assert res, f"{err_msg} with {key}={view[key]} for view {view_name(view)}"
                    assert np.isfinite(view[key]).all(), f"NaN in {key} for view {view_name(view)}"


        # ====================================================================
        # STAGE 5: CORRESPONDENCES (IF CONFIGURED)
        # ====================================================================
        if getattr(self, "n_corres", 0) > 0:
            ref_view = views[0]
            for view in views:
                corres1, corres2, valid = extract_correspondences_from_pts3d(
                    ref_view, view, self.n_corres, self._rng, nneg=getattr(self, "nneg", 0)
                )
                view["corres"] = (corres1, corres2)
                view["valid_corres"] = valid

        # Attach RNG seed for reproducibility
        for view in views:
            view.pop("pose_mask", None)
            view.pop("intr_mask", None)
            view.pop("depth_mask", None)
            view["rng"] = int.from_bytes(self._rng.bytes(4), "big")
            
        return views

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, "undefined resolution"

        if not isinstance(resolutions, list):
            resolutions = [resolutions]

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                width, height = resolution
            assert isinstance(
                width, int
            ), f"Bad type for {width=} {type(width)=}, should be int"
            assert isinstance(
                height, int
            ), f"Bad type for {height=} {type(height)=}, should be int"
            self._resolutions.append((width, height))

    def _crop_resize_if_necessary(
        self, image, depthmap, intrinsics, resolution, rng=None, info=None
    ):
        """This function:
        - first downsizes the image with LANCZOS inteprolation,
          which is better than bilinear interpolation in
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        # downscale with lanczos interpolation so that image.size == resolution
        # cropping centered on the principal point
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        assert min_margin_x > W / 5, f"Bad principal point in view={info}"
        assert min_margin_y > H / 5, f"Bad principal point in view={info}"
        # the new window will be a rectangle of size (2*min_margin_x, 2*min_margin_y) centered on (cx,cy)
        l, t = cx - min_margin_x, cy - min_margin_y
        r, b = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (l, t, r, b)
        image, depthmap, intrinsics = cropping.crop_image_depthmap(
            image, depthmap, intrinsics, crop_bbox
        )

        # transpose the resolution if necessary
        W, H = image.size  # new size

        # high-quality Lanczos down-scaling
        target_resolution = np.array(resolution)
        if self.aug_crop > 1:
            target_resolution += (
                rng.integers(0, self.aug_crop)
                if not self.seq_aug_crop
                else self.delta_target_resolution
            )
        image, depthmap, intrinsics = cropping.rescale_image_depthmap(
            image, depthmap, intrinsics, target_resolution
        )

        # actual cropping (if necessary) with bilinear interpolation
        intrinsics2 = cropping.camera_matrix_of_crop(
            intrinsics, image.size, resolution, offset_factor=0.5
        )
        crop_bbox = cropping.bbox_from_intrinsics_in_out(
            intrinsics, intrinsics2, resolution
        )
        image, depthmap, intrinsics2 = cropping.crop_image_depthmap(
            image, depthmap, intrinsics, crop_bbox
        )

        return image, depthmap, intrinsics2


def is_good_type(key, v):
    """returns (is_good, err_msg)"""
    if isinstance(v, (str, int, tuple)):
        return True, None
    if v.dtype not in (np.float32, torch.float32, bool, np.int32, np.int64, np.uint8):
        return False, f"bad {v.dtype=}"
    return True, None


def view_name(view, batch_index=None):
    def sel(x):
        return x[batch_index] if batch_index not in (None, slice(None)) else x

    db = sel(view["dataset"])
    label = sel(view["label"])
    instance = sel(view["instance"])
    return f"{db}/{label}/{instance}"


def transpose_to_landscape(view):
    height, width = view["true_shape"]

    if width < height:
        # rectify portrait to landscape
        assert view["img"].shape == (3, height, width)
        view["img"] = view["img"].swapaxes(1, 2)

        assert view["valid_mask"].shape == (height, width)
        view["valid_mask"] = view["valid_mask"].swapaxes(0, 1)

        assert view["depthmap"].shape == (height, width)
        view["depthmap"] = view["depthmap"].swapaxes(0, 1)

        assert view["pts3d"].shape == (height, width, 3)
        view["pts3d"] = view["pts3d"].swapaxes(0, 1)

        # transpose x and y pixels
        view["camera_intrinsics"] = view["camera_intrinsics"][[1, 0, 2]]

        assert view["ray_map"].shape == (height, width, 6)
        view["ray_map"] = view["ray_map"].swapaxes(0, 1)

        assert view["sky_mask"].shape == (height, width)
        view["sky_mask"] = view["sky_mask"].swapaxes(0, 1)

        if "corres" in view:
            # transpose correspondences x and y
            view["corres"][0] = view["corres"][0][:, [1, 0]]
            view["corres"][1] = view["corres"][1][:, [1, 0]]
