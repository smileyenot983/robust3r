"""KITTI Odometry calibration, pose, and LiDAR projection helpers."""

from pathlib import Path

import numpy as np


PROJECTION_KEYS = ("P0", "P1", "P2", "P3")


def read_calibration(path):
    """Read a KITTI odometry calibration file into 3x4 matrices."""
    path = Path(path)
    calibration = {}
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            key, separator, values = line.partition(":")
            if not separator:
                raise ValueError(
                    f"Malformed KITTI calibration line {line_number} in {path}"
                )
            numbers = np.fromstring(values, sep=" ", dtype=np.float64)
            if numbers.size != 12:
                raise ValueError(
                    f"KITTI calibration entry {key!r} in {path} must contain "
                    f"12 values, found {numbers.size}"
                )
            calibration[key] = numbers.reshape(3, 4)

    missing = [key for key in PROJECTION_KEYS if key not in calibration]
    if missing:
        raise ValueError(f"KITTI calibration {path} is missing {missing}")
    return calibration


def projection_calibrations_match(left, right, *, atol=1e-9):
    return all(
        np.allclose(left[key], right[key], rtol=0.0, atol=atol)
        for key in PROJECTION_KEYS
    )


def resolve_velodyne_to_camera0(
    sequence, calibration, all_calibrations, *, atol=1e-9
):
    """Resolve ``Tr``, including the known missing entries in sequences 00--02."""
    if "Tr" in calibration:
        return homogeneous_transform(calibration["Tr"])

    matching = []
    for candidate_sequence, candidate in all_calibrations.items():
        if "Tr" not in candidate:
            continue
        if projection_calibrations_match(calibration, candidate, atol=atol):
            matching.append((candidate_sequence, candidate["Tr"]))

    if not matching:
        raise ValueError(
            f"KITTIOdometry sequence {sequence!r} calibration has no Tr and no "
            "calibration with identical P0-P3 supplies one"
        )

    reference = matching[0][1]
    disagreements = [
        candidate_sequence
        for candidate_sequence, transform in matching[1:]
        if not np.allclose(reference, transform, rtol=0.0, atol=atol)
    ]
    if disagreements:
        sources = [candidate_sequence for candidate_sequence, _ in matching]
        raise ValueError(
            f"KITTIOdometry sequence {sequence!r} calibration has no Tr and "
            f"matching calibration sources disagree: {sources}"
        )
    return homogeneous_transform(reference)


def homogeneous_transform(matrix_3x4):
    matrix_3x4 = np.asarray(matrix_3x4, dtype=np.float64)
    if matrix_3x4.shape != (3, 4):
        raise ValueError(f"Expected a 3x4 transform, got {matrix_3x4.shape}")
    transform = np.eye(4, dtype=np.float64)
    transform[:3] = matrix_3x4
    return transform


def camera2_parameters(calibration):
    """Return K and the rectified camera-0 to camera-2 transform from P2."""
    projection = np.asarray(calibration["P2"], dtype=np.float64)
    intrinsics = projection[:, :3]
    try:
        translation = np.linalg.solve(intrinsics, projection[:, 3])
    except np.linalg.LinAlgError as exc:
        raise ValueError("KITTI P2 has a singular intrinsic matrix") from exc
    camera2_from_camera0 = np.eye(4, dtype=np.float64)
    camera2_from_camera0[:3, 3] = translation
    return intrinsics, camera2_from_camera0


def load_poses(path):
    """Load KITTI camera-0-to-world poses as homogeneous matrices."""
    path = Path(path)
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            values = np.fromstring(line, sep=" ", dtype=np.float64)
            if values.size != 12:
                raise ValueError(
                    f"KITTI pose line {line_number} in {path} must contain 12 "
                    f"values, found {values.size}"
                )
            rows.append(homogeneous_transform(values.reshape(3, 4)))
    if not rows:
        raise ValueError(f"KITTI pose file is empty: {path}")
    return rows


def project_velodyne_to_depth(
    points, image_shape, intrinsics, camera_from_velodyne, *, max_depth=80.0
):
    """Project Velodyne XYZ points to sparse metric camera-Z depth."""
    points = np.asarray(points)
    if points.ndim != 2 or points.shape[1] not in (3, 4):
        raise ValueError(f"Velodyne points must have shape (N, 3/4), got {points.shape}")
    height, width = (int(image_shape[0]), int(image_shape[1]))
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image shape {image_shape}")
    if max_depth <= 0:
        raise ValueError(f"max_depth must be positive, got {max_depth}")

    xyz = points[:, :3].astype(np.float64, copy=False)
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    if not len(xyz):
        return np.zeros((height, width), dtype=np.float32)

    rotation = np.asarray(camera_from_velodyne, dtype=np.float64)[:3, :3]
    translation = np.asarray(camera_from_velodyne, dtype=np.float64)[:3, 3]
    camera_points = xyz @ rotation.T + translation
    z = camera_points[:, 2]
    valid = np.isfinite(camera_points).all(axis=1) & (z > 0.0) & (z <= max_depth)
    camera_points = camera_points[valid]
    z = z[valid]
    if not len(camera_points):
        return np.zeros((height, width), dtype=np.float32)

    pixels_h = camera_points @ np.asarray(intrinsics, dtype=np.float64).T
    pixels = pixels_h[:, :2] / pixels_h[:, 2:3]
    pixel_x = np.rint(pixels[:, 0]).astype(np.int64)
    pixel_y = np.rint(pixels[:, 1]).astype(np.int64)
    inside = (
        (pixel_x >= 0)
        & (pixel_x < width)
        & (pixel_y >= 0)
        & (pixel_y < height)
    )
    pixel_x = pixel_x[inside]
    pixel_y = pixel_y[inside]
    z = z[inside]

    depth = np.full(height * width, np.inf, dtype=np.float64)
    linear_indices = pixel_y * width + pixel_x
    np.minimum.at(depth, linear_indices, z)
    depth[~np.isfinite(depth)] = 0.0
    return depth.reshape(height, width).astype(np.float32)
