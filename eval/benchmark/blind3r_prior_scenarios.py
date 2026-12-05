"""Deterministic Blind3r robustness scenarios for eval/benchmark."""

from __future__ import annotations

import math
import random
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch


PRIOR_CASE_ABSENT = 0
PRIOR_CASE_CLEAN = 1
PRIOR_CASE_MILD = 2
PRIOR_CASE_MEDIUM = 3
PRIOR_CASE_STRONG = 3
PRIOR_CASE_WRONG = 4
WRONG_PRIOR_FRACTION = 0.25

def _as_generator(seed: int, device) -> torch.Generator:
    try:
        generator = torch.Generator(device=device)
    except (RuntimeError, TypeError):
        generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


def _rand(shape, reference, seed: int) -> torch.Tensor:
    return torch.rand(
        shape,
        generator=_as_generator(seed, reference.device),
        device=reference.device,
        dtype=reference.dtype,
    )


def _randn_like(reference, seed: int) -> torch.Tensor:
    return torch.randn(
        reference.shape,
        generator=_as_generator(seed, reference.device),
        device=reference.device,
        dtype=reference.dtype,
    )


def _uniform(shape, reference, seed: int, low: float, high: float) -> torch.Tensor:
    return _rand(shape, reference, seed) * (high - low) + low


def _signed_uniform(shape, reference, seed: int, low: float, high: float) -> torch.Tensor:
    magnitude = _uniform(shape, reference, seed, low, high)
    sign = torch.where(
        _rand(shape, reference, seed + 1) < 0.5,
        reference.new_tensor(-1.0),
        reference.new_tensor(1.0),
    )
    return sign * magnitude


def _bool_like(value: bool, reference) -> torch.Tensor:
    return torch.full_like(reference, bool(value), dtype=torch.bool)


def _long_like(value: int, reference) -> torch.Tensor:
    return torch.full(reference.shape, int(value), dtype=torch.long, device=reference.device)


def _depth_prior(view: dict) -> torch.Tensor:
    return view.get("depthmap_prior", view["depthmap"])


def _pose_prior(view: dict) -> torch.Tensor:
    return view.get("camera_pose_prior", view["camera_pose"])


def _intrinsics_prior(view: dict) -> torch.Tensor:
    return view.get("camera_intrinsics_prior", view["camera_intrinsics"])


def _clean_relative_pose(batch: Sequence[dict], view_idx: int) -> torch.Tensor:
    """Express each model pose prior in the first prior camera coordinates."""
    anchor_inverse = torch.linalg.inv(_pose_prior(batch[0]))
    return anchor_inverse @ _pose_prior(batch[view_idx])


def _reset_clean_priors(
    batch: Sequence[dict], view_idx: int, anchor_inverse: torch.Tensor
) -> None:
    view = batch[view_idx]
    view["camera_pose_noised"] = anchor_inverse @ _pose_prior(view)
    view["camera_intrinsics_noised"] = _intrinsics_prior(view).clone()
    view["depthmap_noised"] = _depth_prior(view).clone()


def _set_img(view: dict, present: bool) -> None:
    view["img_mask"] = _bool_like(present, view["img_mask"])


def _set_presence(view: dict, poseintr: bool, depth: bool) -> None:
    view["pose_present"] = _bool_like(poseintr, view["pose_present"])
    view["intrinsics_present"] = _bool_like(poseintr, view["intrinsics_present"])
    view["depth_present"] = _bool_like(depth, view["depth_present"])
    view["pose_prior_case"] = _long_like(
        PRIOR_CASE_CLEAN if poseintr else PRIOR_CASE_ABSENT,
        view["pose_present"],
    )
    view["intrinsics_prior_case"] = _long_like(
        PRIOR_CASE_CLEAN if poseintr else PRIOR_CASE_ABSENT,
        view["intrinsics_present"],
    )
    view["depth_prior_case"] = _long_like(
        PRIOR_CASE_CLEAN if depth else PRIOR_CASE_ABSENT,
        view["depth_present"],
    )


def _mark_poseintr_case(view: dict, case: int) -> None:
    view["pose_prior_case"] = _long_like(case, view["pose_present"])
    view["intrinsics_prior_case"] = _long_like(case, view["intrinsics_present"])


def _mark_depth_case(view: dict, case: int) -> None:
    view["depth_prior_case"] = _long_like(case, view["depth_present"])


def _reset_batch_clean(batch: Sequence[dict]) -> None:
    if not batch:
        raise ValueError("Cannot apply a prior scenario to an empty batch")
    anchor_inverse = torch.linalg.inv(_pose_prior(batch[0]))
    for view_idx, view in enumerate(batch):
        _reset_clean_priors(batch, view_idx, anchor_inverse)
        _set_img(view, True)
        _set_presence(view, poseintr=True, depth=True)


def _apply_static(batch: Sequence[dict], img: bool, poseintr: bool, depth: bool) -> None:
    _reset_batch_clean(batch)
    for view in batch:
        _set_img(view, img)
        _set_presence(view, poseintr=poseintr, depth=depth)


def _drop_depth(view: dict) -> None:
    view["depth_present"] = _bool_like(False, view["depth_present"])
    _mark_depth_case(view, PRIOR_CASE_ABSENT)


def _drop_poseintr(view: dict) -> None:
    view["pose_present"] = _bool_like(False, view["pose_present"])
    view["intrinsics_present"] = _bool_like(False, view["intrinsics_present"])
    _mark_poseintr_case(view, PRIOR_CASE_ABSENT)


def _copy_depth_from(batch: Sequence[dict], dst_idx: int, src_idx: int, case: int) -> None:
    batch[dst_idx]["depthmap_noised"] = _depth_prior(batch[src_idx]).clone()
    batch[dst_idx]["depth_present"] = _bool_like(True, batch[dst_idx]["depth_present"])
    _mark_depth_case(batch[dst_idx], case)


def _copy_poseintr_from(batch: Sequence[dict], dst_idx: int, src_idx: int, case: int) -> None:
    batch[dst_idx]["camera_pose_noised"] = _clean_relative_pose(batch, src_idx)
    batch[dst_idx]["camera_intrinsics_noised"] = _intrinsics_prior(
        batch[src_idx]
    ).clone()
    batch[dst_idx]["pose_present"] = _bool_like(True, batch[dst_idx]["pose_present"])
    batch[dst_idx]["intrinsics_present"] = _bool_like(True, batch[dst_idx]["intrinsics_present"])
    _mark_poseintr_case(batch[dst_idx], case)


def _wrong_source_idx(view_idx: int, num_views: int) -> int:
    if num_views < 2:
        raise ValueError("wrong-prior scenarios require at least two views")
    src_idx = (view_idx + num_views // 2) % num_views
    if src_idx == view_idx:
        src_idx = (view_idx + 1) % num_views
    return src_idx


def _random_rotation(batch_size: int, min_deg: float, max_deg: float, reference, seed: int) -> torch.Tensor:
    axis = _randn_like(reference.new_empty(batch_size, 3), seed)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    angle = _signed_uniform((batch_size,), reference, seed + 1, min_deg, max_deg)
    angle = angle * (math.pi / 180.0)

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c = torch.cos(angle)
    s = torch.sin(angle)
    c1 = 1.0 - c

    rot = reference.new_zeros(batch_size, 3, 3)
    rot[:, 0, 0] = c + x * x * c1
    rot[:, 0, 1] = x * y * c1 - z * s
    rot[:, 0, 2] = x * z * c1 + y * s
    rot[:, 1, 0] = y * x * c1 + z * s
    rot[:, 1, 1] = c + y * y * c1
    rot[:, 1, 2] = y * z * c1 - x * s
    rot[:, 2, 0] = z * x * c1 - y * s
    rot[:, 2, 1] = z * y * c1 + x * s
    rot[:, 2, 2] = c + z * z * c1
    return rot


def _make_corrupt_pose(camera_pose: torch.Tensor, view_idx: int, seed: int, severity: str) -> torch.Tensor:
    corrupt = camera_pose.clone()
    if view_idx == 0:
        return corrupt

    if severity == "mild":
        rot_range = (1.0, 3.0)
        trans_range = (0.02, 0.05)
    elif severity == "medium":
        rot_range = (3.0, 5.0)
        trans_range = (0.05, 0.10)
    elif severity == "strong":
        rot_range = (5.0, 10.0)
        trans_range = (0.10, 0.20)
    else:
        raise ValueError(f"Unknown pose corruption severity: {severity}")

    batch_size = corrupt.shape[0]
    rot_noise = _random_rotation(batch_size, rot_range[0], rot_range[1], corrupt, seed + 17)
    translation = corrupt[:, :3, 3]
    translation_norm = translation.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    direction = _randn_like(translation, seed + 23)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    drift_pct = _uniform((batch_size, 1), corrupt, seed + 29, trans_range[0], trans_range[1])
    drift = direction * translation_norm * drift_pct
    corrupt[:, :3, :3] = rot_noise @ corrupt[:, :3, :3]
    corrupt[:, :3, 3] = corrupt[:, :3, 3] + drift
    return corrupt


def _make_corrupt_intrinsics(camera_intrinsics: torch.Tensor, img: torch.Tensor, seed: int, severity: str) -> torch.Tensor:
    corrupt = camera_intrinsics.clone()
    batch_size = corrupt.shape[0]
    height, width = img.shape[-2:]
    if severity == "mild":
        focal_range = (0.01, 0.03)
        center_range = (0.005, 0.01)
    elif severity == "medium":
        focal_range = (0.03, 0.05)
        center_range = (0.01, 0.02)
    elif severity == "strong":
        focal_range = (0.05, 0.10)
        center_range = (0.02, 0.04)
    else:
        raise ValueError(f"Unknown intrinsics corruption severity: {severity}")
    fx_scale = 1.0 + _signed_uniform((batch_size,), corrupt, seed + 37, focal_range[0], focal_range[1])
    fy_scale = 1.0 + _signed_uniform((batch_size,), corrupt, seed + 41, focal_range[0], focal_range[1])
    cx_shift = _signed_uniform((batch_size,), corrupt, seed + 43, center_range[0], center_range[1]) * width
    cy_shift = _signed_uniform((batch_size,), corrupt, seed + 47, center_range[0], center_range[1]) * height
    corrupt[:, 0, 0] = corrupt[:, 0, 0] * fx_scale
    corrupt[:, 1, 1] = corrupt[:, 1, 1] * fy_scale
    corrupt[:, 0, 2] = corrupt[:, 0, 2] + cx_shift
    corrupt[:, 1, 2] = corrupt[:, 1, 2] + cy_shift
    return corrupt


def _make_corrupt_depth(depthmap: torch.Tensor, seed: int, severity: str) -> torch.Tensor:
    corrupt = depthmap.clone()
    valid = torch.isfinite(corrupt) & (corrupt > 0)
    if not valid.any():
        return corrupt
    if severity == "mild":
        scale_range = (0.00, 0.03)
        noise_range = (0.01, 0.02)
        dropout_range = (0.02, 0.05)
        outlier_range = (0.00, 0.01)
    elif severity == "medium":
        scale_range = (0.03, 0.07)
        noise_range = (0.03, 0.05)
        dropout_range = (0.05, 0.10)
        outlier_range = (0.01, 0.02)
    elif severity == "strong":
        scale_range = (0.07, 0.10)
        noise_range = (0.05, 0.08)
        dropout_range = (0.10, 0.20)
        outlier_range = (0.02, 0.05)
    else:
        raise ValueError(f"Unknown depth corruption severity: {severity}")

    batch_size = corrupt.shape[0]
    per_view_shape = (batch_size,) + (1,) * (corrupt.ndim - 1)
    scale = 1.0 + _signed_uniform(per_view_shape, corrupt, seed + 49, scale_range[0], scale_range[1])
    noise_std = _uniform(per_view_shape, corrupt, seed + 51, noise_range[0], noise_range[1])
    dropout_prob = _uniform(per_view_shape, corrupt, seed + 57, dropout_range[0], dropout_range[1])
    outlier_prob = _uniform(per_view_shape, corrupt, seed + 65, outlier_range[0], outlier_range[1])

    scaled = corrupt * scale
    corrupt[valid] = scaled[valid]
    noise = _randn_like(corrupt, seed + 53) * noise_std * corrupt.clamp_min(1e-3)
    corrupt[valid] = corrupt[valid] + noise[valid]
    dropout_mask = _rand(corrupt.shape, corrupt, seed + 59) < dropout_prob
    corrupt[valid & dropout_mask] = 0.0

    valid_after_dropout = torch.isfinite(corrupt) & (corrupt > 0)
    if valid_after_dropout.any():
        min_depth = corrupt[valid_after_dropout].min()
        max_depth = corrupt[valid_after_dropout].max()
        random_depth = _rand(corrupt.shape, corrupt, seed + 61) * (max_depth - min_depth) + min_depth
        outlier_mask = _rand(corrupt.shape, corrupt, seed + 67) < outlier_prob
        corrupt[valid_after_dropout & outlier_mask] = random_depth[valid_after_dropout & outlier_mask]
    return corrupt.clamp_min(0.0)


def _corrupt_depth(view: dict, seed: int, severity: str) -> None:
    view["depthmap_noised"] = _make_corrupt_depth(
        view["depthmap_noised"], seed, severity
    )
    view["depth_present"] = _bool_like(True, view["depth_present"])
    case = {
        "mild": PRIOR_CASE_MILD,
        "medium": PRIOR_CASE_MEDIUM,
        "strong": PRIOR_CASE_STRONG,
    }[severity]
    _mark_depth_case(view, case)


def _corrupt_poseintr(view: dict, view_idx: int, seed: int, severity: str) -> None:
    view["camera_pose_noised"] = _make_corrupt_pose(
        view["camera_pose_noised"], view_idx, seed, severity
    )
    view["camera_intrinsics_noised"] = _make_corrupt_intrinsics(
        view["camera_intrinsics_noised"],
        view["img"],
        seed,
        severity,
    )
    view["pose_present"] = _bool_like(True, view["pose_present"])
    view["intrinsics_present"] = _bool_like(True, view["intrinsics_present"])
    case = {
        "mild": PRIOR_CASE_MILD,
        "medium": PRIOR_CASE_MEDIUM,
        "strong": PRIOR_CASE_STRONG,
    }[severity]
    _mark_poseintr_case(view, case)


def _apply_sparse_depth(batch: Sequence[dict], density: float, seed: int) -> None:
    """Keep an exact deterministic fraction of valid depth pixels per sample."""
    if not 0.0 < density <= 1.0:
        raise ValueError(f"Sparse depth density must be in (0, 1], got {density}")
    _apply_static(batch, img=True, poseintr=False, depth=True)
    for view_idx, view in enumerate(batch):
        source_prior = view["depthmap_noised"]
        sparse = torch.zeros_like(source_prior)
        for sample_idx in range(sparse.shape[0]):
            source = source_prior[sample_idx]
            valid = torch.isfinite(source) & (source > 0)
            if "valid_mask" in view:
                valid = valid & view["valid_mask"][sample_idx].to(
                    device=source.device, dtype=torch.bool
                )
            valid_indices = torch.nonzero(valid.reshape(-1), as_tuple=False).flatten()
            keep_count = int(round(float(valid_indices.numel()) * density))
            if valid_indices.numel() > 0:
                keep_count = max(1, min(keep_count, int(valid_indices.numel())))
                generator = _as_generator(
                    seed + view_idx * 1009 + sample_idx * 9176,
                    source.device,
                )
                order = torch.randperm(
                    valid_indices.numel(), generator=generator, device=source.device
                )[:keep_count]
                selected = valid_indices[order]
                sparse[sample_idx].view(-1)[selected] = source.reshape(-1)[selected]
        view["depthmap_noised"] = sparse
        view["depth_present"] = _bool_like(True, view["depth_present"])
        view["depth_prior_density"] = torch.full_like(
            view["depth_present"], float(density), dtype=torch.float32
        )
        _mark_depth_case(view, PRIOR_CASE_CLEAN)


def _wrong_frame_indices(num_views: int, seed: int, fraction: float = WRONG_PRIOR_FRACTION) -> Tuple[int, ...]:
    if num_views < 2:
        raise ValueError("wrong-prior scenarios require at least two views")
    num_wrong = max(1, int(math.ceil(num_views * fraction)))
    num_wrong = min(num_wrong, num_views)
    return tuple(sorted(random.Random(int(seed)).sample(range(num_views), num_wrong)))


def _apply_wrong_depth(batch: Sequence[dict], seed: int) -> None:
    for view_idx in _wrong_frame_indices(len(batch), seed):
        _copy_depth_from(batch, view_idx, _wrong_source_idx(view_idx, len(batch)), PRIOR_CASE_WRONG)


def _apply_wrong_poseintr(batch: Sequence[dict], seed: int) -> None:
    for view_idx in _wrong_frame_indices(len(batch), seed):
        _copy_poseintr_from(batch, view_idx, _wrong_source_idx(view_idx, len(batch)), PRIOR_CASE_WRONG)


def _apply_depth_lag(batch: Sequence[dict], lag: int) -> None:
    for dst_idx, view in enumerate(batch):
        src_idx = dst_idx - lag
        if src_idx < 0:
            _drop_depth(view)
        else:
            _copy_depth_from(batch, dst_idx, src_idx, PRIOR_CASE_CLEAN)


def _apply_poseintr_lag(batch: Sequence[dict], lag: int) -> None:
    for dst_idx, view in enumerate(batch):
        src_idx = dst_idx - lag
        if src_idx < 0:
            _drop_poseintr(view)
        else:
            _copy_poseintr_from(batch, dst_idx, src_idx, PRIOR_CASE_CLEAN)


def _apply_async(batch: Sequence[dict], depth_lag: Optional[int] = None, poseintr_lag: Optional[int] = None) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=True)
    if depth_lag is not None:
        _apply_depth_lag(batch, depth_lag)
    if poseintr_lag is not None:
        _apply_poseintr_lag(batch, poseintr_lag)


def _apply_interleaved(batch: Sequence[dict]) -> None:
    _reset_batch_clean(batch)
    for view_idx, view in enumerate(batch):
        if view_idx % 4 < 2:
            _set_img(view, True)
            _set_presence(view, poseintr=False, depth=False)
        else:
            _set_img(view, False)
            _set_presence(view, poseintr=False, depth=True)

def _apply_midskip(batch: Sequence[dict]) -> None:
    _reset_batch_clean(batch)

    num_views = len(batch)
    dropout_start = num_views // 4
    dropout_end = 3 * num_views // 4  # Middle 50% of frames

    for view_idx, view in enumerate(batch):
        rgb_available = not (dropout_start <= view_idx < dropout_end)

        _set_img(view, rgb_available)
        _set_presence(
            view,
            poseintr=False,
            depth=True,
        )

def _recovery_windows(num_views: int) -> Mapping[str, Tuple[int, int]]:
    num_views = int(num_views)
    if num_views < 4:
        raise ValueError(f"recovery scenarios require at least 4 views, got {num_views}")

    outer_window = num_views // 4
    stress_start = outer_window
    stress_end = num_views - outer_window
    return {
        "pre_window": (0, stress_start),
        "stress_window": (stress_start, stress_end),
        "post_window": (stress_end, num_views),
    }


def _apply_recovery_blind_async(batch: Sequence[dict], seed: int) -> None:
    stress_start, stress_end = _recovery_windows(len(batch))["stress_window"]
    _reset_batch_clean(batch)
    for view_idx, view in enumerate(batch):
        _set_img(view, not (stress_start <= view_idx < stress_end))
        _set_presence(view, poseintr=True, depth=True)


def _apply_recovery_clean_reference(batch: Sequence[dict], seed: int) -> None:
    _recovery_windows(len(batch))
    _apply_static(batch, img=True, poseintr=True, depth=True)


def _scenario_rgb_only(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=False, depth=False)


def _scenario_rgb_depth(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=False, depth=True)


def _scenario_rgb_pose(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)
    for view in batch:
        view["intrinsics_present"] = _bool_like(False, view["intrinsics_present"])
        view["intrinsics_prior_case"] = _long_like(PRIOR_CASE_ABSENT, view["intrinsics_present"])


def _scenario_rgb_intrinsics(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)
    for view in batch:
        view["pose_present"] = _bool_like(False, view["pose_present"])
        view["pose_prior_case"] = _long_like(PRIOR_CASE_ABSENT, view["pose_present"])


def _scenario_rgb_poseintr(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)


def _scenario_rgb_depth_poseintr(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=True)


def _scenario_no_rgb_depth(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=False, poseintr=False, depth=True)


def _scenario_no_rgb_depth_poseintr(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=False, poseintr=True, depth=True)


### CORRUPT DEPTH
def _scenario_rgb_corrupt_depth_mild(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=False, depth=True)
    for view_idx, view in enumerate(batch):
        _corrupt_depth(view, seed + view_idx * 101, severity="mild")

def _scenario_rgb_corrupt_depth_medium(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=False, depth=True)
    for view_idx, view in enumerate(batch):
        _corrupt_depth(view, seed + view_idx * 101, severity="medium")

def _scenario_rgb_corrupt_depth_strong(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=False, depth=True)
    for view_idx, view in enumerate(batch):
        _corrupt_depth(view, seed + view_idx * 101, severity="strong")

### CORRUPT POSEINTR
def _scenario_rgb_corrupt_poseintr_mild(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)
    for view_idx, view in enumerate(batch):
        _corrupt_poseintr(view, view_idx, seed + view_idx * 101, severity="mild")

def _scenario_rgb_corrupt_poseintr_medium(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)
    for view_idx, view in enumerate(batch):
        _corrupt_poseintr(view, view_idx, seed + view_idx * 101, severity="medium")

def _scenario_rgb_corrupt_poseintr_strong(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)
    for view_idx, view in enumerate(batch):
        _corrupt_poseintr(view, view_idx, seed + view_idx * 101, severity="strong")


### CORRUPT DEPTH + POSEINTR
def _scenario_rgb_corrupt_depth_corrupt_poseintr_mild(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=True)
    for view_idx, view in enumerate(batch):
        view_seed = seed + view_idx * 101
        _corrupt_depth(view, view_seed, severity="mild")
        _corrupt_poseintr(view, view_idx, view_seed + 100003, severity="mild")

def _scenario_rgb_corrupt_depth_corrupt_poseintr_medium(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=True)
    for view_idx, view in enumerate(batch):
        view_seed = seed + view_idx * 101
        _corrupt_depth(view, view_seed, severity="medium")
        _corrupt_poseintr(view, view_idx, view_seed + 100003, severity="medium")

def _scenario_rgb_corrupt_depth_corrupt_poseintr_strong(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=True)
    for view_idx, view in enumerate(batch):
        view_seed = seed + view_idx * 101
        _corrupt_depth(view, view_seed, severity="strong")
        _corrupt_poseintr(view, view_idx, view_seed + 100003, severity="strong")

### WRONG DEPTH / POSEINTR
def _scenario_rgb_wrong_depth(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=False, depth=True)
    _apply_wrong_depth(batch, seed)


def _scenario_rgb_wrong_poseintr(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=False)
    _apply_wrong_poseintr(batch, seed)


def _scenario_rgb_wrong_depth_wrong_poseintr(batch: Sequence[dict], seed: int) -> None:
    _apply_static(batch, img=True, poseintr=True, depth=True)
    _apply_wrong_depth(batch, seed)
    _apply_wrong_poseintr(batch, seed)


SCENARIO_APPLIERS: Dict[str, Callable[[Sequence[dict], int], None]] = {
    "rgb_only": _scenario_rgb_only,
    "rgb_depth": _scenario_rgb_depth,
    "rgb_pose": _scenario_rgb_pose,
    "rgb_intrinsics": _scenario_rgb_intrinsics,
    "rgb_poseintr": _scenario_rgb_poseintr,
    "rgb_depth_poseintr": _scenario_rgb_depth_poseintr,

    "no_rgb_depth": _scenario_no_rgb_depth,
    "no_rgb_depth_poseintr": _scenario_no_rgb_depth_poseintr,
    
    "rgb_sparse_depth01": lambda b, s: _apply_sparse_depth(b, 0.01, s),
    "rgb_sparse_depth05": lambda b, s: _apply_sparse_depth(b, 0.05, s),
    "rgb_sparse_depth25": lambda b, s: _apply_sparse_depth(b, 0.25, s),
    "rgb_sparse_depth50": lambda b, s: _apply_sparse_depth(b, 0.5, s),
    "rgb_sparse_depth75": lambda b, s: _apply_sparse_depth(b, 0.75, s),
    
    "rgb_corrupt_depth_mild": _scenario_rgb_corrupt_depth_mild,
    "rgb_corrupt_depth_medium": _scenario_rgb_corrupt_depth_medium,
    "rgb_corrupt_depth_strong": _scenario_rgb_corrupt_depth_strong,
    
    "rgb_corrupt_poseintr_mild": _scenario_rgb_corrupt_poseintr_mild,
    "rgb_corrupt_poseintr_medium": _scenario_rgb_corrupt_poseintr_medium,
    "rgb_corrupt_poseintr_strong": _scenario_rgb_corrupt_poseintr_strong,

    "rgb_corrupt_depth_corrupt_poseintr_mild": _scenario_rgb_corrupt_depth_corrupt_poseintr_mild,
    "rgb_corrupt_depth_corrupt_poseintr_medium": _scenario_rgb_corrupt_depth_corrupt_poseintr_medium,
    "rgb_corrupt_depth_corrupt_poseintr_strong": _scenario_rgb_corrupt_depth_corrupt_poseintr_strong,
    
    "rgb_wrong_depth": _scenario_rgb_wrong_depth,
    "rgb_wrong_poseintr": _scenario_rgb_wrong_poseintr,
    "rgb_wrong_depth_wrong_poseintr": _scenario_rgb_wrong_depth_wrong_poseintr,

    "rgb_depth_lag1_poseintr": lambda b, s: _apply_async(b, depth_lag=1),
    "rgb_depth_lag2_poseintr": lambda b, s: _apply_async(b, depth_lag=2),
    "rgb_depth_poseintr_lag1": lambda b, s: _apply_async(b, poseintr_lag=1),
    "rgb_depth_poseintr_lag2": lambda b, s: _apply_async(b, poseintr_lag=2),
    "rgb_depth_lag1_poseintr_lag1": lambda b, s: _apply_async(b, depth_lag=1, poseintr_lag=1),
    "rgb_depth_lag2_poseintr_lag2": lambda b, s: _apply_async(b, depth_lag=2, poseintr_lag=2),

    "rgb2_no_rgb_depth_poseintr2": lambda b, s: _apply_interleaved(b),
    "midskip": lambda b, s: _apply_midskip(b),

    "recovery_clean_reference": _apply_recovery_clean_reference,
    "recovery_blind_async": _apply_recovery_blind_async,
}

SCENARIO_GROUPS: Mapping[str, Tuple[str, ...]] = {
    "input_modalities": (
        "rgb_only",
        "rgb_depth",
        "rgb_pose",
        "rgb_intrinsics",
        "rgb_poseintr",
        "rgb_depth_poseintr",
        "no_rgb_depth",
        "no_rgb_depth_poseintr",
    ),
    "sparse_depth": (
        "rgb_sparse_depth01",
        "rgb_sparse_depth05",
        "rgb_sparse_depth25",
        "rgb_sparse_depth50",
        "rgb_sparse_depth75",
    ),
    "corrupted_priors": (
        "rgb_corrupt_depth_mild",
        "rgb_corrupt_depth_medium",
        "rgb_corrupt_depth_strong",

        "rgb_corrupt_poseintr_mild",
        "rgb_corrupt_poseintr_medium",
        "rgb_corrupt_poseintr_strong",

        # "rgb_corrupt_depth_corrupt_poseintr_mild",
        # "rgb_corrupt_depth_corrupt_poseintr_medium",
        # "rgb_corrupt_depth_corrupt_poseintr_strong",

        # "rgb_wrong_depth_poseintr",
        # "rgb_depth_wrong_poseintr",
        # "rgb_wrong_depth_wrong_poseintr",
    ),
    "async_priors": (
        "rgb_depth_lag1_poseintr",
        "rgb_depth_lag2_poseintr",
        "rgb_depth_poseintr_lag1",
        "rgb_depth_poseintr_lag2",
        "rgb_depth_lag1_poseintr_lag1",
        "rgb_depth_lag2_poseintr_lag2",
    ),
    "interleaved": ("rgb2_no_rgb_depth_poseintr2",
                    "midskip"),
    "recovery": ("recovery_clean_reference", "recovery_blind_async"),
}


def _ordered_unique(names: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for name in names:
        if name not in seen:
            result.append(name)
            seen.add(name)
    return result


ALL_SCENARIOS: Tuple[str, ...] = tuple(
    _ordered_unique(name for group in SCENARIO_GROUPS.values() for name in group)
)


def resolve_scenarios(scenarios: Optional[str | Iterable[str]]) -> List[str]:
    if scenarios is None:
        return list(ALL_SCENARIOS)
    if isinstance(scenarios, str):
        value = scenarios.strip()
        if value.lower() in ("", "all"):
            return list(ALL_SCENARIOS)
        selectors = [part.strip() for part in value.split(",") if part.strip()]
    else:
        selectors = [str(name).strip() for name in scenarios if str(name).strip()]

    resolved = []
    unknown = []
    for selector in selectors:
        if selector in SCENARIO_GROUPS:
            resolved.extend(SCENARIO_GROUPS[selector])
        elif selector in SCENARIO_APPLIERS:
            resolved.append(selector)
        else:
            unknown.append(selector)
    if unknown:
        valid = sorted(set(SCENARIO_APPLIERS) | set(SCENARIO_GROUPS) | {"all"})
        raise ValueError(f"Unknown robustness scenario/group: {unknown}. Valid: {valid}")
    return _ordered_unique(resolved)


def apply_scenario(batch: Sequence[dict], name: str, seed: int = 0) -> Sequence[dict]:
    try:
        applier = SCENARIO_APPLIERS[name]
    except KeyError as exc:
        raise ValueError(f"Unknown robustness scenario: {name}") from exc
    applier(batch, int(seed))
    return batch


def scenario_windows(name: str, num_views: int = 16) -> Mapping[str, Tuple[int, int]]:
    if name in ("recovery_clean_reference", "recovery_blind_async"):
        return _recovery_windows(num_views)
    return {}


def scenario_metadata(name: str) -> Dict[str, object]:
    """Return plot/table metadata shared by every result row."""
    if name not in SCENARIO_APPLIERS:
        raise ValueError(f"Unknown robustness scenario: {name}")
    metadata: Dict[str, object] = {
        "scenario_family": "other",
        "paper_split": "main",
        "severity": "clean",
        "severity_index": 0,
        "depth_density": "",
        "affected_fraction": "",
        "depth_lag": 0,
        "camera_lag": 0,
    }
    if name in SCENARIO_GROUPS["input_modalities"]:
        metadata["scenario_family"] = "input_modalities"
    if name in SCENARIO_GROUPS["sparse_depth"]:
        metadata["scenario_family"] = "sparse_depth"
        density_by_name = {
            "rgb_sparse_depth01": 0.01,
            "rgb_sparse_depth05": 0.05,
            "rgb_sparse_depth25": 0.25,
            "rgb_sparse_depth50": 0.5,
            "rgb_sparse_depth75": 0.75,

        }
        metadata["depth_density"] = density_by_name[name]
    if "corrupt" in name:
        metadata["scenario_family"] = "corrupted_priors"
        for severity_index, severity in enumerate(("mild", "medium", "strong"), start=1):
            if name.endswith(severity):
                metadata["severity"] = severity
                metadata["severity_index"] = severity_index
                break
        if "corrupt_depth_corrupt_poseintr" in name:
            metadata["paper_split"] = "supplement"
    if "wrong" in name:
        metadata["scenario_family"] = "wrong_priors"
        metadata["severity"] = "wrong"
        metadata["affected_fraction"] = WRONG_PRIOR_FRACTION
        if "wrong_depth_wrong_poseintr" in name:
            metadata["paper_split"] = "supplement"
    if "lag" in name:
        metadata["scenario_family"] = "async_priors"
        if "depth_lag1" in name:
            metadata["depth_lag"] = 1
        elif "depth_lag2" in name:
            metadata["depth_lag"] = 2
        if "poseintr_lag1" in name:
            metadata["camera_lag"] = 1
        elif "poseintr_lag2" in name:
            metadata["camera_lag"] = 2
        if metadata["depth_lag"] == 1 or metadata["camera_lag"] == 1:
            metadata["paper_split"] = "supplement"
    if name == "rgb2_no_rgb_depth_poseintr2":
        metadata["scenario_family"] = "interleaved"
    if name.startswith("recovery_"):
        metadata["scenario_family"] = "recovery"
    if name.startswith("no_rgb") or name in ("depth_only", "depth_poseintr"):
        metadata["paper_split"] = "supplement"
    return metadata
