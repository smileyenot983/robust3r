"""Depth and camera metrics for the Robust3R benchmark.

The array-level helpers are intentionally independent of torch/evo so their
geometry and masking behavior can be unit-tested in a lightweight environment.
"""

from __future__ import annotations

from typing import Dict, Iterable, Sequence

import numpy as np


DEPTH_EVALUATION_MIN = 1e-6

METRIC_NAMES = (
    "acc",
    "comp",
    "chamfer",
    "nc",
    "depth_abs_rel",
    "depth_rmse",
    "depth_delta1",
    # "depth_invalid_fraction",
    "camera_ate",
    "camera_rpe_trans",
    "camera_rpe_rot",
)


def symmetric_chamfer_distance(accuracy: float, completeness: float) -> float:
    """Return the symmetric unsquared Chamfer distance in the input units."""
    accuracy = float(accuracy)
    completeness = float(completeness)
    if not np.isfinite(accuracy) or not np.isfinite(completeness):
        raise ValueError("Chamfer distance requires finite accuracy and completeness")
    if accuracy < 0.0 or completeness < 0.0:
        raise ValueError("Chamfer distance requires non-negative distances")
    return (accuracy + completeness) / 2.0


def deterministic_subsample_indices(num_points: int, max_points: int) -> np.ndarray:
    """Return ordered, deterministic indices capped at ``max_points``."""
    num_points = int(num_points)
    max_points = int(max_points)
    if num_points < 0:
        raise ValueError("num_points cannot be negative")
    if max_points <= 0:
        raise ValueError("max_points must be positive")
    if num_points <= max_points:
        return np.arange(num_points, dtype=np.int64)
    return np.linspace(0, num_points - 1, num=max_points, dtype=np.int64)


def voxel_downsample_once(
    vertices: np.ndarray,
    colors: np.ndarray,
    voxel_size: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Average XYZRGB values within a deterministic axis-aligned voxel grid."""
    vertices = np.asarray(vertices)
    colors = np.asarray(colors)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"vertices must have shape (N, 3), got {vertices.shape}")
    if colors.shape != vertices.shape:
        raise ValueError(
            f"colors must match vertices shape {vertices.shape}, got {colors.shape}"
        )
    if not np.isfinite(voxel_size) or voxel_size <= 0:
        raise ValueError(f"voxel_size must be finite and positive, got {voxel_size}")
    if len(vertices) == 0:
        return vertices.copy(), colors.copy()
    if not np.isfinite(vertices).all() or not np.isfinite(colors).all():
        raise ValueError("voxel inputs must contain only finite XYZRGB values")

    origin = vertices.min(axis=0)
    voxel_indices = np.floor((vertices - origin) / voxel_size).astype(np.int64)
    grid_shape = voxel_indices.max(axis=0) + 1
    grid_volume = (
        int(grid_shape[0]) * int(grid_shape[1]) * int(grid_shape[2])
    )
    if grid_volume <= np.iinfo(np.int64).max:
        keys = voxel_indices[:, 0] + int(grid_shape[0]) * (
            voxel_indices[:, 1] + int(grid_shape[1]) * voxel_indices[:, 2]
        )
        _, inverse = np.unique(keys, return_inverse=True)
    else:
        _, inverse = np.unique(voxel_indices, axis=0, return_inverse=True)

    counts = np.bincount(inverse).astype(np.float64)
    downsampled_vertices = np.column_stack(
        [
            np.bincount(inverse, weights=vertices[:, axis]) / counts
            for axis in range(3)
        ]
    )
    downsampled_colors = np.column_stack(
        [
            np.bincount(inverse, weights=colors[:, axis]) / counts
            for axis in range(3)
        ]
    )
    return (
        downsampled_vertices.astype(vertices.dtype, copy=False),
        downsampled_colors.astype(colors.dtype, copy=False),
    )


def voxel_downsample_to_max_points(
    vertices: np.ndarray,
    colors: np.ndarray,
    max_points: int | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Voxel-downsample a cloud to a deterministic hard point-count cap."""
    if max_points is None:
        return vertices, colors
    if isinstance(max_points, bool) or not isinstance(max_points, (int, np.integer)):
        raise ValueError(
            f"max_points must be a positive integer or null, got {max_points!r}"
        )
    max_points = int(max_points)
    if max_points <= 0:
        raise ValueError(f"max_points must be positive, got {max_points}")
    if len(vertices) <= max_points:
        return vertices, colors

    extent = np.ptp(vertices, axis=0)
    diagonal = float(np.linalg.norm(extent))
    if not np.isfinite(diagonal):
        raise ValueError("point-cloud extent is not finite")
    if diagonal == 0:
        return (
            vertices.mean(axis=0, keepdims=True),
            colors.mean(axis=0, keepdims=True),
        )

    voxel_size = diagonal / np.sqrt(float(max_points))
    voxel_size = max(voxel_size, np.finfo(np.float64).eps)
    candidate_vertices = vertices
    candidate_colors = colors
    for _ in range(8):
        candidate_vertices, candidate_colors = voxel_downsample_once(
            vertices,
            colors,
            voxel_size,
        )
        if len(candidate_vertices) <= max_points:
            return candidate_vertices, candidate_colors
        count_ratio = len(candidate_vertices) / float(max_points)
        voxel_size *= max(1.25, count_ratio ** (1.0 / 3.0))

    keep = deterministic_subsample_indices(len(candidate_vertices), max_points)
    return candidate_vertices[keep], candidate_colors[keep]


def depth_metrics_from_arrays(
    predicted_depths: Sequence[np.ndarray],
    ground_truth_depths: Sequence[np.ndarray],
    valid_masks: Sequence[np.ndarray],
) -> Dict[str, float]:
    """Compute metric-depth errors over all valid pixels in a scene.

    Finite non-positive predictions are floored and reported as invalid;
    non-finite predictions remain a hard evaluation failure.
    """
    predicted_values = []
    ground_truth_values = []
    evaluated_pixel_count = 0
    nonpositive_pixel_count = 0
    for frame_index, (predicted, ground_truth, valid) in enumerate(
        zip(predicted_depths, ground_truth_depths, valid_masks)
    ):
        predicted = np.asarray(predicted, dtype=np.float64)
        ground_truth = np.asarray(ground_truth, dtype=np.float64)
        valid = np.asarray(valid, dtype=bool)
        if predicted.shape != ground_truth.shape or valid.shape != ground_truth.shape:
            raise ValueError(
                "Depth metric shape mismatch: "
                f"pred={predicted.shape}, gt={ground_truth.shape}, mask={valid.shape}"
            )
        valid = valid & np.isfinite(ground_truth) & (ground_truth > 0.0)
        finite = np.isfinite(predicted)
        nan_mask = valid & np.isnan(predicted)
        posinf_mask = valid & np.isposinf(predicted)
        neginf_mask = valid & np.isneginf(predicted)
        negative_mask = valid & finite & (predicted < 0.0)
        zero_mask = valid & finite & (predicted == 0.0)
        nonfinite = nan_mask | posinf_mask | neginf_mask
        nonpositive = negative_mask | zero_mask
        if np.any(nonfinite):
            first_bad_pixel = tuple(
                int(index) for index in np.argwhere(nonfinite)[0]
            )
            first_bad_value = float(predicted[first_bad_pixel])
            finite_valid_values = predicted[valid & finite]
            finite_min = (
                float(np.min(finite_valid_values))
                if finite_valid_values.size
                else None
            )
            finite_max = (
                float(np.max(finite_valid_values))
                if finite_valid_values.size
                else None
            )
            evaluated_pixels = int(np.count_nonzero(valid))
            nonfinite_pixels = int(np.count_nonzero(nonfinite))
            raise ValueError(
                "Predicted depth is non-finite at ground-truth-valid pixels: "
                f"frame_index={frame_index}, "
                f"first_bad_pixel={first_bad_pixel}, "
                f"first_bad_value={first_bad_value!r}, "
                f"evaluated_pixels={evaluated_pixels}, "
                f"nonfinite_pixels={nonfinite_pixels}, "
                f"nonfinite_fraction={nonfinite_pixels / evaluated_pixels:.12g}, "
                f"nan={int(np.count_nonzero(nan_mask))}, "
                f"posinf={int(np.count_nonzero(posinf_mask))}, "
                f"neginf={int(np.count_nonzero(neginf_mask))}, "
                f"negative={int(np.count_nonzero(negative_mask))}, "
                f"zero={int(np.count_nonzero(zero_mask))}, "
                f"finite_min={finite_min!r}, "
                f"finite_max={finite_max!r}"
            )
        if np.any(valid):
            evaluated_pixel_count += int(np.count_nonzero(valid))
            nonpositive_pixel_count += int(np.count_nonzero(nonpositive))
            if np.any(nonpositive):
                predicted = predicted.copy()
                predicted[nonpositive] = DEPTH_EVALUATION_MIN
            predicted_values.append(predicted[valid])
            ground_truth_values.append(ground_truth[valid])

    if not predicted_values:
        raise ValueError("Depth evaluation has no valid predicted/ground-truth pixels")

    predicted = np.concatenate(predicted_values)
    ground_truth = np.concatenate(ground_truth_values)
    residual = predicted - ground_truth
    ratio = np.maximum(predicted / ground_truth, ground_truth / predicted)
    return {
        "depth_abs_rel": float(np.mean(np.abs(residual) / ground_truth)),
        "depth_rmse": float(np.sqrt(np.mean(residual**2))),
        "depth_delta1": float(np.mean(ratio < 1.25)),
        # "depth_invalid_fraction": float(
        #     nonpositive_pixel_count / evaluated_pixel_count
        # ),
    }


def _umeyama_similarity(source: np.ndarray, target: np.ndarray):
    """Return scale, rotation, translation mapping source points to target."""
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Expected matching Nx3 point sets, got {source.shape}, {target.shape}")
    if len(source) < 2:
        raise ValueError("At least two camera centers are required for Sim(3) alignment")

    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    variance = np.mean(np.sum(source_centered**2, axis=1))
    if variance <= np.finfo(np.float64).eps:
        # A collapsed trajectory is a poor but measurable prediction. Align its
        # centroid without scale correction rather than silently dropping it.
        return 1.0, np.eye(3), target_mean - source_mean

    covariance = target_centered.T @ source_centered / len(source)
    left, singular_values, right_t = np.linalg.svd(covariance)
    sign = np.ones(3, dtype=np.float64)
    if np.linalg.det(left @ right_t) < 0:
        sign[-1] = -1.0
    rotation = left @ np.diag(sign) @ right_t
    scale = float(np.sum(singular_values * sign) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def _rotation_angle_degrees(rotation: np.ndarray) -> float:
    cosine = (np.trace(rotation) - 1.0) * 0.5
    return float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))


def camera_metrics_from_poses(
    predicted_poses: Iterable[np.ndarray],
    ground_truth_poses: Iterable[np.ndarray],
) -> Dict[str, float]:
    """Compute Sim(3)-aligned ATE and consecutive-frame RPE.

    Poses are camera-to-world 4x4 matrices, matching Blind3r and the existing
    ``eval/relpose`` convention.
    """
    predicted = np.asarray(list(predicted_poses), dtype=np.float64)
    ground_truth = np.asarray(list(ground_truth_poses), dtype=np.float64)
    if predicted.shape != ground_truth.shape or predicted.ndim != 3 or predicted.shape[1:] != (4, 4):
        raise ValueError(
            f"Expected matching Nx4x4 trajectories, got {predicted.shape}, {ground_truth.shape}"
        )
    if len(predicted) < 2:
        raise ValueError("At least two poses are required for trajectory metrics")
    if not np.isfinite(predicted).all() or not np.isfinite(ground_truth).all():
        raise ValueError("Camera trajectories contain non-finite values")

    scale, rotation, translation = _umeyama_similarity(
        predicted[:, :3, 3], ground_truth[:, :3, 3]
    )
    aligned = predicted.copy()
    aligned[:, :3, 3] = (
        scale * (rotation @ predicted[:, :3, 3].T)
    ).T + translation
    aligned[:, :3, :3] = rotation[None] @ predicted[:, :3, :3]

    ate = np.sqrt(np.mean(np.sum((aligned[:, :3, 3] - ground_truth[:, :3, 3]) ** 2, axis=1)))
    translation_errors = []
    rotation_errors = []
    for index in range(len(aligned) - 1):
        predicted_delta = np.linalg.inv(aligned[index]) @ aligned[index + 1]
        ground_truth_delta = np.linalg.inv(ground_truth[index]) @ ground_truth[index + 1]
        error = np.linalg.inv(ground_truth_delta) @ predicted_delta
        translation_errors.append(np.linalg.norm(error[:3, 3]))
        rotation_errors.append(_rotation_angle_degrees(error[:3, :3]))

    return {
        "camera_ate": float(ate),
        "camera_rpe_trans": float(np.sqrt(np.mean(np.square(translation_errors)))),
        "camera_rpe_rot": float(np.sqrt(np.mean(np.square(rotation_errors)))),
    }


def compute_depth_metrics(batch, predictions) -> Dict[str, float]:
    """Torch-facing depth metric adapter using predicted self-view point maps."""
    predicted_depths = []
    ground_truth_depths = []
    valid_masks = []
    for view, prediction in zip(batch, predictions):
        if "pts3d_in_self_view" not in prediction:
            raise KeyError("Prediction is missing pts3d_in_self_view")
        predicted = prediction["pts3d_in_self_view"][..., 2].detach().cpu().numpy()
        ground_truth = view["depthmap"].detach().cpu().numpy()
        valid = view["valid_mask"].detach().cpu().numpy().astype(bool)
        for sample_index in range(predicted.shape[0]):
            predicted_depths.append(predicted[sample_index])
            ground_truth_depths.append(ground_truth[sample_index])
            valid_masks.append(valid[sample_index])
    return depth_metrics_from_arrays(predicted_depths, ground_truth_depths, valid_masks)


def compute_camera_metrics(batch, predictions) -> Dict[str, float]:
    """Torch-facing trajectory metric adapter for Blind3r pose encodings."""
    from dust3r.utils.camera import pose_encoding_to_camera

    predicted_poses = []
    ground_truth_poses = []
    for view, prediction in zip(batch, predictions):
        if "camera_pose" not in prediction:
            raise KeyError("Prediction is missing camera_pose")
        pose_encoding = prediction["camera_pose"].detach()
        if pose_encoding.shape[-2:] == (4, 4):
            predicted = pose_encoding
        else:
            predicted = pose_encoding_to_camera(pose_encoding)
        ground_truth = view["camera_pose"].detach()
        # The benchmark currently collates one scene at a time. Keep this
        # explicit so a future batch-size change cannot mix trajectories.
        if predicted.shape[0] != 1 or ground_truth.shape[0] != 1:
            raise ValueError("Camera metrics require one scene per benchmark batch")
        predicted_poses.append(predicted[0].cpu().numpy())
        ground_truth_poses.append(ground_truth[0].cpu().numpy())
    return camera_metrics_from_poses(predicted_poses, ground_truth_poses)
