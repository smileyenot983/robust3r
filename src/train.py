# --------------------------------------------------------
# training code for CUT3R
# --------------------------------------------------------
# References:
# DUSt3R: https://github.com/naver/dust3r
# --------------------------------------------------------
import datetime
import json
import numpy as np
import os
import time
import math
from collections import defaultdict
from pathlib import Path
from typing import Sized

import torch
import torch.backends.cudnn as cudnn
from torch.distributed.elastic.multiprocessing.errors import record

torch.backends.cuda.matmul.allow_tf32 = True  # for gpu >= Ampere and pytorch >= 1.12

from math import inf  # Used by saved model expressions.
from transformers import PreTrainedModel
from dust3r.architectures.Blind3r import Blind3r, ARCroco3DStereoConfig, strip_module


from dust3r.datasets import get_data_loader
from dust3r.datasets.base.base_multiview_dataset import (
    BAD_POSE_JUMP_PROB,
    BAD_POSE_ROT_DEG,
    BAD_POSE_TRANS_PCT,
)
from dust3r.losses import *  # noqa: F401, needed when loading the model
from dust3r.inference import loss_of_one_batch, loss_of_one_batch_tbptt  # noqa
from dust3r.utils.render import get_render_results
import dust3r.utils.path_to_croco  # noqa: F401
import croco.utils.misc as misc  # noqa
from croco.utils.misc import NativeScalerWithGradNormCount as NativeScaler  # noqa

import hydra
from omegaconf import ListConfig, OmegaConf
import logging
import pathlib
import random
import builtins
import shutil

from accelerate import Accelerator
from accelerate import DistributedDataParallelKwargs, InitProcessGroupKwargs
from accelerate.logging import get_logger
from datetime import timedelta
import torch.multiprocessing

torch.multiprocessing.set_sharing_strategy("file_descriptor")

printer = get_logger(__name__)
logging.getLogger("httpcore").setLevel(logging.WARNING)

import trackio
        

def setup_for_distributed(accelerator: Accelerator):
    """
    This function disables printing when not in master process
    """
    builtin_print = builtins.print

    def print(*args, **kwargs):
        force = kwargs.pop("force", False)
        force = force or (accelerator.num_processes > 8)
        if accelerator.is_main_process or force:
            now = datetime.datetime.now().time()
            builtin_print("[{}] ".format(now), end="")  # print with time stamp
            builtin_print(*args, **kwargs)

    builtins.print = print

def save_ply(filepath, vertices, colors):
    """
    Saves a point cloud to a PLY file.
    vertices: numpy array of shape (N, 3)
    colors: numpy array of shape (N, 3), values in [0, 1]
    """
    assert vertices.shape == colors.shape
    
    # Create the header
    header = "ply\n"
    header += "format ascii 1.0\n"
    header += f"element vertex {len(vertices)}\n"
    header += "property float x\n"
    header += "property float y\n"
    header += "property float z\n"
    header += "property uchar red\n"
    header += "property uchar green\n"
    header += "property uchar blue\n"
    header += "end_header\n"
    
    # Convert colors to 0-255 uint8
    colors_u8 = (colors * 255).clip(0, 255).astype(np.uint8)
    
    # Stack data
    data = np.hstack([vertices, colors_u8])
    
    # Save
    np.savetxt(filepath, data, fmt="%.4f %.4f %.4f %d %d %d", header=header, comments="")
    print(f"Saved: {filepath}")

def save_current_code(outdir):
    now = datetime.datetime.now()  # current date and time
    date_time = now.strftime("%m_%d-%H:%M:%S")
    src_dir = "."
    dst_dir = os.path.join(outdir, "code", "{}".format(date_time))
    shutil.copytree(
        src_dir,
        dst_dir,
        ignore=shutil.ignore_patterns(
            ".vscode*",
            "assets*",
            "example*",
            "checkpoints*",
            "OLD*",
            "logs*",
            "out*",
            "runs*",
            "*.png",
            "*.mp4",
            "*__pycache__*",
            "*.git*",
            "*.idea*",
            "*.zip",
            "*.jpg",
        ),
        dirs_exist_ok=True,
    )
    return dst_dir


def _to_loggable_scalar(value):
    if isinstance(value, torch.Tensor):
        if value.ndim > 0:
            return None
        value = value.detach().cpu().item()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)) and math.isfinite(float(value)):
        return float(value)
    return None


TRACKIO_TRAIN_KEYS = {
    "loss",
    "pose_loss",
}

TRACKIO_TEST_KEYS = {
    "loss_avg",
    "pose_loss_avg",
}


def _log_trackio_scalars(prefix, stats, step):
    if prefix == "train":
        keep_keys = TRACKIO_TRAIN_KEYS
    elif prefix.startswith("test/"):
        keep_keys = TRACKIO_TEST_KEYS
    else:
        keep_keys = set()

    payload = {}
    for name, value in stats.items():
        if name not in keep_keys:
            continue

        scalar = _to_loggable_scalar(value)
        if scalar is not None:
            payload[f"{prefix}/{name}"] = scalar

    if payload:
        trackio.log(payload, step=step)


def _json_ready_stats(stats):
    out = {}
    for name, value in stats.items():
        scalar = _to_loggable_scalar(value)
        if scalar is not None:
            out[name] = scalar
    return out


BLIND3R_EVAL_MODES = [
    "rgb_only",
    "rgb_pose",
    "rgb_intr",
    "rgb_depth",
    "rgb_all",
    "rgb_all_bad_pose",
    "rgb_all_bad_intr",
    "rgb_all_bad_depth",
    "rgb_all_bad_all",
    "no_rgb_all",
    "no_rgb_all_bad_pose",
    "no_rgb_all_bad_depth",
    # "no_rgb_pose",
    # "no_rgb_intr",
    "no_rgb_depth",
    "rgb2_poseintr2",
    "depth2_poseintr2",
    "rgbdepth2_poseintr2",
]

DEFAULT_SAVE_PCD_MODES = ("rgb_only", "rgb_all", "no_rgb_all")

PRIOR_CASE_ABSENT = 0
PRIOR_CASE_CLEAN = 1
PRIOR_CASE_WRONG = 4


def _resolve_blind3r_eval_modes(args):
    if not ("test_masked" in args and args.test_masked):
        return [None]

    eval_modes = getattr(args, "eval_modes", None)
    if eval_modes is None:
        return BLIND3R_EVAL_MODES

    if isinstance(eval_modes, str):
        eval_modes = eval_modes.strip()
        if eval_modes.lower() in ("", "none", "null"):
            return BLIND3R_EVAL_MODES
        modes = [mode.strip() for mode in eval_modes.split(",") if mode.strip()]
    elif isinstance(eval_modes, (list, tuple, ListConfig)):
        modes = [str(mode).strip() for mode in eval_modes if str(mode).strip()]
    else:
        raise TypeError(
            "eval_modes must be null, a comma-separated string, or a list of mode names"
        )

    unknown_modes = sorted(set(modes) - set(BLIND3R_EVAL_MODES))
    if unknown_modes:
        raise ValueError(
            f"Unknown eval_modes: {unknown_modes}. Valid modes: {BLIND3R_EVAL_MODES}"
        )
    if not modes:
        raise ValueError("eval_modes was provided but no valid mode names were found")
    return modes


def _resolve_save_pcd_modes(args):
    save_pcd_modes = getattr(args, "save_pcd_modes", None)
    if save_pcd_modes is None:
        modes = list(DEFAULT_SAVE_PCD_MODES)
    elif isinstance(save_pcd_modes, str):
        save_pcd_modes = save_pcd_modes.strip()
        if save_pcd_modes.lower() in ("", "none", "null", "false", "0"):
            modes = []
        else:
            modes = [mode.strip() for mode in save_pcd_modes.split(",") if mode.strip()]
    elif isinstance(save_pcd_modes, (list, tuple, ListConfig)):
        modes = [str(mode).strip() for mode in save_pcd_modes if str(mode).strip()]
    else:
        raise TypeError(
            "save_pcd_modes must be null, a comma-separated string, or a list of mode names"
        )

    unknown_modes = sorted(set(modes) - set(BLIND3R_EVAL_MODES))
    if unknown_modes:
        raise ValueError(
            f"Unknown save_pcd_modes: {unknown_modes}. Valid modes: {BLIND3R_EVAL_MODES}"
        )
    return set(modes)


def _get_nonnegative_int_arg(args, name, default):
    value = getattr(args, name, default)
    if value is None:
        return default
    value = int(value)
    if value < 0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return value


def _should_save_eval_pcd(
    save_pcd_modes, save_pcd_num_batches, modality_mask, batch_idx
):
    return (
        modality_mask in save_pcd_modes
        and save_pcd_num_batches > 0
        and batch_idx < save_pcd_num_batches
    )


def _safe_path_component(value):
    value = str(value).strip()
    safe = "".join(c if c.isalnum() or c in "._-" else "_" for c in value)
    safe = safe.strip("._")
    return safe or "dataset"


def _save_eval_pcd_samples(batch, preds, viz_dir, modality_mask, batch_idx, args):
    save_pcd_num_samples = _get_nonnegative_int_arg(args, "save_pcd_num_samples", 1)
    if save_pcd_num_samples <= 0:
        return

    curr_batch_size = preds[0]["pts3d_in_other_view"].shape[0]
    num_samples = min(save_pcd_num_samples, curr_batch_size)
    for sample_idx in range(num_samples):
        scene_pts = []
        scene_colors = []

        for view_idx, view_pred in enumerate(preds):
            pts = (
                view_pred["pts3d_in_other_view"][sample_idx]
                .detach()
                .cpu()
                .numpy()
            )
            img_tensor = batch[view_idx]["img"][sample_idx].detach().cpu()
            rgb = (img_tensor.permute(1, 2, 0).numpy() + 1) * 0.5

            valid_mask = np.linalg.norm(pts, axis=-1) > 1e-6
            scene_pts.append(pts[valid_mask])
            scene_colors.append(rgb[valid_mask])

        if len(scene_pts) == 0:
            continue

        full_pts = np.concatenate(scene_pts, axis=0)
        full_colors = np.concatenate(scene_colors, axis=0)
        fname = f"batch{batch_idx}_sample{sample_idx}_mask[{modality_mask}].ply"
        filepath = os.path.join(viz_dir, fname)
        print(f"Saving debug cloud to {filepath}...")
        save_ply(filepath, full_pts, full_colors)


def _set_bool_like(value, reference):
    return torch.full_like(reference, bool(value), dtype=torch.bool)


def _set_long_like(value, reference):
    if isinstance(reference, torch.Tensor):
        shape = reference.shape
        device = reference.device
    else:
        shape = ()
        device = None
    return torch.full(shape, int(value), dtype=torch.long, device=device)


def _reset_clean_priors(view):
    view["camera_pose_noised"] = view["camera_pose"].clone()
    view["camera_intrinsics_noised"] = view["camera_intrinsics"].clone()
    if "depthmap" in view:
        view["depthmap_noised"] = view["depthmap"].clone()


def _random_rotation(batch_size, max_deg, device, dtype):
    """
    Sample a small random 3D rotation for each batch element.

    This simulates realistic pose drift/calibration error instead of applying
    the same fixed rotation to every sample.
    """
    axis = torch.randn(batch_size, 3, device=device, dtype=dtype)
    axis = axis / axis.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    angle = (torch.rand(batch_size, device=device, dtype=dtype) * 2.0 - 1.0)
    angle = angle * (max_deg * math.pi / 180.0)

    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    c = torch.cos(angle)
    s = torch.sin(angle)
    C = 1.0 - c

    R = torch.zeros(batch_size, 3, 3, device=device, dtype=dtype)

    R[:, 0, 0] = c + x * x * C
    R[:, 0, 1] = x * y * C - z * s
    R[:, 0, 2] = x * z * C + y * s

    R[:, 1, 0] = y * x * C + z * s
    R[:, 1, 1] = c + y * y * C
    R[:, 1, 2] = y * z * C - x * s

    R[:, 2, 0] = z * x * C - y * s
    R[:, 2, 1] = z * y * C + x * s
    R[:, 2, 2] = c + z * z * C

    return R


def _make_bad_pose(
    camera_pose,
    view_idx=None,
    rot_deg=8.0,
    trans_pct=0.15,
    jump_prob=0.05,
):
    """
    Create a realistic bad pose prior.

    Simulates odometry/extrinsic error with:
      - random rotation drift
      - translation drift proportional to camera baseline
      - rare larger pose jumps

    View 0 is kept clean because it defines the relative coordinate frame.
    """
    bad_pose = camera_pose.clone()

    # View 0 is the anchor pose in your dataloader, so do not corrupt it.
    if view_idx == 0:
        return bad_pose

    B = bad_pose.shape[0]
    device = bad_pose.device
    dtype = bad_pose.dtype

    # Random rotational drift.
    R_noise = _random_rotation(B, rot_deg, device, dtype)

    # Translation error proportional to the current camera baseline.
    t = bad_pose[:, :3, 3]
    t_norm = t.norm(dim=-1, keepdim=True).clamp_min(1e-3)

    direction = torch.randn_like(t)
    direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)

    # Normal drift.
    drift_mag = t_norm * trans_pct * torch.rand(B, 1, device=device, dtype=dtype)
    t_noise = direction * drift_mag

    # Rare odometry failure / pose jump.
    jump_mask = (torch.rand(B, 1, device=device, dtype=dtype) < jump_prob).to(dtype)
    jump_noise = direction * t_norm * 0.75
    t_noise = t_noise + jump_mask * jump_noise

    bad_pose[:, :3, :3] = R_noise @ bad_pose[:, :3, :3]
    bad_pose[:, :3, 3] = bad_pose[:, :3, 3] + t_noise

    return bad_pose


def _make_bad_intrinsics(camera_intrinsics, img, severe=True):
    """
    Create a realistic bad intrinsics prior.

    Simulates camera calibration error by perturbing:
      - focal length fx/fy
      - principal point cx/cy

    The corruption is random per sample, rather than one fixed global error.
    """
    K = camera_intrinsics.clone()

    B = K.shape[0]
    device = K.device
    dtype = K.dtype
    height, width = img.shape[-2:]

    if severe:
        # Bad but still plausible calibration.
        focal_noise_pct = 0.20
        center_noise_pct = 0.08
    else:
        # Mild calibration error.
        focal_noise_pct = 0.08
        center_noise_pct = 0.03

    fx_scale = 1.0 + (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * focal_noise_pct
    fy_scale = 1.0 + (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * focal_noise_pct

    cx_shift = (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * center_noise_pct * width
    cy_shift = (torch.rand(B, device=device, dtype=dtype) * 2.0 - 1.0) * center_noise_pct * height

    K[:, 0, 0] = K[:, 0, 0] * fx_scale
    K[:, 1, 1] = K[:, 1, 1] * fy_scale
    K[:, 0, 2] = K[:, 0, 2] + cx_shift
    K[:, 1, 2] = K[:, 1, 2] + cy_shift

    return K


def _make_bad_depth(depthmap, severe=True):
    """
    Create a realistic bad depth prior.

    Simulates depth sensor degradation with:
      - scale/bias error
      - range-dependent noise
      - missing measurements / holes
      - random outlier depths

    This is stronger than depth * scale because pure scale corruption is mostly
    canceled by the model's min/max depth normalization.
    """
    bad = depthmap.clone()
    valid = torch.isfinite(bad) & (bad > 0)

    if not valid.any():
        return bad

    if severe:
        scale = 1.35
        bias = 0.08
        noise_std = 0.15
        dropout_prob = 0.30
        outlier_prob = 0.10
    else:
        scale = 1.15
        bias = 0.02
        noise_std = 0.05
        dropout_prob = 0.10
        outlier_prob = 0.02

    # Global scale/bias error, like depth calibration or scale drift.
    bad[valid] = bad[valid] * scale + bias

    # Local range-dependent noise. This changes depth structure, so it survives normalization.
    noise = torch.randn_like(bad) * noise_std * bad.clamp_min(1e-3)
    bad[valid] = bad[valid] + noise[valid]

    # Missing measurements / holes.
    dropout_mask = torch.rand_like(bad) < dropout_prob
    bad[valid & dropout_mask] = 0.0

    # Random wrong depth values.
    valid_after_dropout = torch.isfinite(bad) & (bad > 0)
    if valid_after_dropout.any():
        min_d = bad[valid_after_dropout].min()
        max_d = bad[valid_after_dropout].max()

        random_depth = torch.rand_like(bad) * (max_d - min_d) + min_d
        outlier_mask = torch.rand_like(bad) < outlier_prob

        bad[valid & outlier_mask] = random_depth[valid & outlier_mask]

    return bad.clamp_min(0.0)

def _set_eval_presence(view, pose, intrinsics, depth):
    view["pose_present"] = _set_bool_like(pose, view["pose_present"])
    view["intrinsics_present"] = _set_bool_like(intrinsics, view["intrinsics_present"])
    view["depth_present"] = _set_bool_like(depth, view["depth_present"])
    view["pose_prior_case"] = _set_long_like(
        PRIOR_CASE_CLEAN if pose else PRIOR_CASE_ABSENT,
        view["pose_present"],
    )
    view["intrinsics_prior_case"] = _set_long_like(
        PRIOR_CASE_CLEAN if intrinsics else PRIOR_CASE_ABSENT,
        view["intrinsics_present"],
    )
    view["depth_prior_case"] = _set_long_like(
        PRIOR_CASE_CLEAN if depth else PRIOR_CASE_ABSENT,
        view["depth_present"],
    )


def _set_eval_img_mask(view, img):
    view["img_mask"] = _set_bool_like(img, view["img_mask"])


def _mark_eval_prior_wrong(view, pose=False, intrinsics=False, depth=False):
    if pose:
        view["pose_prior_case"] = _set_long_like(PRIOR_CASE_WRONG, view["pose_present"])
    if intrinsics:
        view["intrinsics_prior_case"] = _set_long_like(PRIOR_CASE_WRONG, view["intrinsics_present"])
    if depth:
        view["depth_prior_case"] = _set_long_like(PRIOR_CASE_WRONG, view["depth_present"])


def _apply_eval_mode(batch, eval_mode, batch_idx=0):
    """
    Apply controlled Blind3r RGB/prior availability settings for evaluation.

    These modes use clean priors and only vary whether RGB, pose,
    intrinsics, and depth are visible to the model.
    """
    if eval_mode is None:
        return

    alternating_modes = {
        "rgb2_poseintr2": (True, False, False, False),
        "depth2_poseintr2": (False, False, False, True),
        "rgbdepth2_poseintr2": (True, False, False, True),
    }
    if eval_mode in alternating_modes:
        writer_mask = alternating_modes[eval_mode]
        reader_mask = (False, True, True, False)
        for view_idx, view in enumerate(batch):
            # Start every eval mode from clean priors.
            _reset_clean_priors(view)
            img, pose, intrinsics, depth = writer_mask if view_idx % 4 < 2 else reader_mask
            _set_eval_img_mask(view, img)
            _set_eval_presence(view, pose, intrinsics, depth)
        return

    bad_modes = {
        "rgb_all_bad_pose": ((True, True, True, True), (True, False, False)),
        "rgb_all_bad_intr": ((True, True, True, True), (False, True, False)),
        "rgb_all_bad_depth": ((True, True, True, True), (False, False, True)),
        "rgb_all_bad_all": ((True, True, True, True), (True, True, True)),
        "no_rgb_all_bad_pose": ((False, True, True, True), (True, False, False)),
        "no_rgb_all_bad_depth": ((False, True, True, True), (False, False, True)),
    }
    if eval_mode in bad_modes:
        (img, pose, intrinsics, depth), (bad_pose, bad_intr, bad_depth) = bad_modes[eval_mode]
        use_balanced_pose_noise = eval_mode in ("rgb_all_bad_pose", "rgb_all_bad_all")
        for view_idx, view in enumerate(batch):
            _reset_clean_priors(view)
            _set_eval_img_mask(view, img)
            _set_eval_presence(view, pose, intrinsics, depth)
            pose_is_bad = bool(bad_pose and pose and view_idx != 0)
            intrinsics_is_bad = bool(bad_intr and intrinsics)
            depth_is_bad = bool(bad_depth and depth)
            if pose_is_bad:
                view["camera_pose_noised"] = _make_bad_pose(
                    view["camera_pose_noised"],
                    view_idx=view_idx,
                    rot_deg=BAD_POSE_ROT_DEG if use_balanced_pose_noise else 30.0,
                    trans_pct=BAD_POSE_TRANS_PCT if use_balanced_pose_noise else 0.50,
                    jump_prob=BAD_POSE_JUMP_PROB if use_balanced_pose_noise else 0.20,
                )
            if intrinsics_is_bad:
                view["camera_intrinsics_noised"] = _make_bad_intrinsics(
                    view["camera_intrinsics_noised"],
                    view["img"],
                    severe=True,
                )
            if depth_is_bad:
                view["depthmap_noised"] = _make_bad_depth(
                    view["depthmap_noised"],
                    severe=True,
                )
            _mark_eval_prior_wrong(
                view,
                pose=pose_is_bad,
                intrinsics=intrinsics_is_bad,
                depth=depth_is_bad,
            )
        return

    #NOTE "no_rgb_pose"/"no_rgb_intr" modes are not needed for eval
    mode_masks = {
        "rgb_only": (True, False, False, False),
        "rgb_pose": (True, True, False, False),
        "rgb_intr": (True, False, True, False),
        "rgb_depth": (True, False, False, True),
        "rgb_all": (True, True, True, True),
        "no_rgb_all": (False, True, True, True),
        # "no_rgb_pose": (False, True, False, False),
        # "no_rgb_intr": (False, False, True, False),
        "no_rgb_depth": (False, False, False, True),
    }
    if eval_mode not in mode_masks:
        raise ValueError(f"Unknown eval mode: {eval_mode}")

    img, pose, intrinsics, depth = mode_masks[eval_mode]

    for view in batch:
        # Start every eval mode from clean priors.
        _reset_clean_priors(view)
        _set_eval_img_mask(view, img)
        _set_eval_presence(view, pose, intrinsics, depth)


def train(args):

    print(f"args.exp_name: {args.exp_name}")
    mixed_precision = "bf16" if bool(args.amp) else "no"

    if args.wandb_logger is not False:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.accum_iter,
            mixed_precision=mixed_precision,
            kwargs_handlers=[
                DistributedDataParallelKwargs(find_unused_parameters=True),
                InitProcessGroupKwargs(timeout=timedelta(seconds=6000)),
            ],
            log_with="trackio",
            project_dir=os.path.join(args.output_dir, "logger_logs")
        )
    else:
        accelerator = Accelerator(
            gradient_accumulation_steps=args.accum_iter,
            mixed_precision=mixed_precision,
            kwargs_handlers=[
                DistributedDataParallelKwargs(find_unused_parameters=True),
                InitProcessGroupKwargs(timeout=timedelta(seconds=6000)),
            ]
        )

    if accelerator.is_main_process:

        trackio.init(project="cuter",
                 name=args.exp_name,
                 config={
                    "epochs": args.epochs,
                 }
            )

    device = accelerator.device

    setup_for_distributed(accelerator)

    printer.info("output_dir: " + args.output_dir)
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)

    if accelerator.is_main_process and args.save_code:
        dst_dir = save_current_code(outdir=args.output_dir)
        printer.info(f"Saving current code to {dst_dir}")


    printer.info("job dir: {}".format(os.path.dirname(os.path.realpath(__file__))))

    # fix the seed
    seed = args.seed + accelerator.state.process_index
    printer.info(
        f"Setting seed to {seed} for process {accelerator.state.process_index}"
    )
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    cudnn.benchmark = args.benchmark

    # training dataset and loader
    printer.info("Building train dataset %s", args.train_dataset)
    #  dataset and loader
    data_loader_train = build_dataset(
        args.train_dataset,
        args.batch_size,
        args.num_workers,
        accelerator=accelerator,
        test=False,
        fixed_length=args.fixed_length
    )
    printer.info("Building test dataset %s", args.test_dataset)
    data_loader_test = {
        dataset.split("(")[0]: build_dataset(
            dataset,
            args.batch_size,
            args.num_workers,
            accelerator=accelerator,
            test=True,
            fixed_length=True
        )
        for dataset in args.test_dataset.split("+")
    }

    # model
    printer.info("Loading model: %s", args.model)
    model: PreTrainedModel = eval(args.model)
    model.collect_diagnostics = bool(getattr(args, "collect_diagnostics", True))
    printer.info(f"All model parameters: {sum(p.numel() for p in model.parameters())}")
    printer.info(
        f"Encoder parameters: {sum(p.numel() for p in model.enc_blocks.parameters())}"
    )
    printer.info(
        f"Decoder parameters: {sum(p.numel() for p in model.dec_blocks.parameters())}"
    )

    printer.info(f">> Creating train criterion = {args.train_criterion}")
    train_criterion = eval(args.train_criterion).to(device)
    printer.info(
        f">> Creating test criterion = {args.test_criterion or args.train_criterion}"
    )
    test_criterion = eval(args.test_criterion or args.criterion).to(device)

    model.to(device)

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
    if args.long_context:
        model.fixed_input_length = False

    if args.raymap_only:
        model.raymap_only = True
    elif args.rgb_only:
        model.rgb_only = True

    if args.pretrained and not args.resume:
        printer.info(f"Loading pretrained: {args.pretrained}")
        ckpt = torch.load(args.pretrained, map_location=device, weights_only=False)
        load_only_encoder = getattr(args, "load_only_encoder", False)
        if load_only_encoder:
            filtered_state_dict = {
                k: v
                for k, v in ckpt["model"].items()
                if "enc_blocks" in k or "patch_embed" in k
            }
            printer.info(
                model.load_state_dict(strip_module(filtered_state_dict), strict=False)
            )
        else:
            printer.info(
                model.load_state_dict(strip_module(ckpt["model"]), strict=False)
            )
        del ckpt  # in case it occupies memory

    # # following timm: set wd as 0 for bias and norm layers
    param_groups = misc.get_parameter_groups(
        model,
        args.weight_decay,
        geom_lr_multiplier=getattr(args, "geom_lr_multiplier", 10.0),
    )
    optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    loss_scaler = NativeScaler(accelerator=accelerator)

    accelerator.even_batches = False
    optimizer, model, data_loader_train = accelerator.prepare(
        optimizer, model, data_loader_train
    )

    def write_log_stats(epoch, train_stats, test_stats):
        if accelerator.is_main_process:
            log_stats = dict(
                epoch=epoch,
                **{f"train/{k}": v for k, v in _json_ready_stats(train_stats).items()},
            )
            for test_name, stats in test_stats.items():
                log_stats.update(
                    {f"test/{test_name}/{k}": v for k, v in _json_ready_stats(stats).items()}
                )

            with open(
                os.path.join(args.output_dir, "log.txt"), mode="a", encoding="utf-8"
            ) as f:
                f.write(json.dumps(log_stats) + "\n")

    def save_model(epoch, fname, best_so_far):
        misc.save_model(
            accelerator=accelerator,
            args=args,
            model_without_ddp=model,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=epoch,
            fname=fname,
            best_so_far=best_so_far,
        )

    best_so_far = misc.load_model(
        args=args, model_without_ddp=model, optimizer=optimizer, loss_scaler=loss_scaler
    )
    if best_so_far is None:
        best_so_far = float("inf")
    printer.info(f"Start training for {args.epochs} epochs")
    start_time = time.time()
    train_stats = test_stats = {}

    test_masks = _resolve_blind3r_eval_modes(args)

    for epoch in range(args.start_epoch, args.epochs + 1):

        # Save immediately the last checkpoint
        if epoch > args.start_epoch:
            if (
                args.save_freq
                and np.allclose(epoch / args.save_freq, int(epoch / args.save_freq))
                or epoch == args.epochs
            ):
                save_model(epoch - 1, "last", best_so_far)

        # Test on multiple datasets
        new_best = False
        if epoch >= 0 and args.eval_freq > 0 and epoch % args.eval_freq == 0:
            # test_stats[dataset_name] = stats
            test_stats = {}
            for test_name, testset in data_loader_test.items():

                for test_mask in test_masks:
                    stats = test_one_epoch(
                        model,
                        test_criterion,
                        testset,
                        accelerator,
                        device,
                        epoch,
                        log_writer=None,
                        args=args,
                        prefix=test_name,
                        modality_mask=test_mask
                    )
                    test_stats_name = test_name if test_mask is None else f"{test_name}/{test_mask}"
                    test_stats[test_stats_name] = stats

                    is_primary_eval = test_mask is None or test_mask == "rgb_all"
                    if is_primary_eval and stats["loss_med"] < best_so_far:
                        best_so_far = stats["loss_med"]
                        new_best = True

                    if accelerator.is_main_process:
                        _log_trackio_scalars(f"test/{test_stats_name}", stats, step=epoch)
          

        # Save more stuff
        write_log_stats(epoch, train_stats, test_stats)
        if epoch > args.start_epoch:
            if args.keep_freq and epoch % args.keep_freq == 0:
                save_model(epoch - 1, str(epoch), best_so_far)
            if new_best:
                save_model(epoch - 1, "best", best_so_far)
        if epoch >= args.epochs:
            break  # exit after writing last test to disk

        # Train
        train_stats = train_one_epoch(
            model,
            train_criterion,
            data_loader_train,
            optimizer,
            accelerator,
            epoch,
            loss_scaler,
            log_writer=None,
            args=args,
        )

        if accelerator.is_main_process:
            _log_trackio_scalars("train", train_stats, step=epoch)

        print(f"train_stats: {train_stats}")

    total_time = time.time() - start_time
    total_time_str = str(datetime.timedelta(seconds=int(total_time)))
    printer.info("Training time {}".format(total_time_str))

    save_final_model(accelerator, args, args.epochs, model, best_so_far=best_so_far)


def save_final_model(accelerator, args, epoch, model_without_ddp, best_so_far=None):
    output_dir = Path(args.output_dir)
    checkpoint_path = output_dir / "checkpoint-final.pth"
    to_save = {
        "args": args,
        "model": (
            model_without_ddp
            if isinstance(model_without_ddp, dict)
            else model_without_ddp.cpu().state_dict()
        ),
        "epoch": epoch,
    }
    if best_so_far is not None:
        to_save["best_so_far"] = best_so_far
    printer.info(f">> Saving model to {checkpoint_path} ...")
    misc.save_on_master(accelerator, to_save, checkpoint_path)


def build_dataset(dataset, batch_size, num_workers, accelerator, test=False, fixed_length=False):
    split = ["Train", "Test"][test]
    printer.info(f"Building {split} Data loader for dataset: {dataset}")
    loader = get_data_loader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_mem=True,
        shuffle=not (test),
        drop_last=not (test),
        accelerator=accelerator,
        fixed_length=fixed_length
    )
    return loader


def train_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: Sized,
    optimizer: torch.optim.Optimizer,
    accelerator: Accelerator,
    epoch: int,
    loss_scaler,
    args,
    log_writer=None,
):
    assert torch.backends.cuda.matmul.allow_tf32 == True

    model.train(True)
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", misc.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    header = "Epoch: [{}]".format(epoch)
    accum_iter = args.accum_iter

    def save_model(epoch, fname, best_so_far):
        misc.save_model(
            accelerator=accelerator,
            args=args,
            model_without_ddp=model,
            optimizer=optimizer,
            loss_scaler=loss_scaler,
            epoch=epoch,
            fname=fname,
            best_so_far=best_so_far,
        )

    if log_writer is not None:
        printer.info("log_dir: {}".format(log_writer.log_dir))

    if hasattr(data_loader, "dataset") and hasattr(data_loader.dataset, "set_epoch"):
        data_loader.dataset.set_epoch(epoch)
    if (
        hasattr(data_loader, "batch_sampler")
        and hasattr(data_loader.batch_sampler, "batch_sampler")
        and hasattr(data_loader.batch_sampler.batch_sampler, "set_epoch")
    ):
        data_loader.batch_sampler.batch_sampler.set_epoch(epoch)

    optimizer.zero_grad()

    for data_iter_step, batch in enumerate(
        metric_logger.log_every(data_loader, args.print_freq, accelerator, header)
    ):
        with accelerator.accumulate(model):
            epoch_f = epoch + data_iter_step / len(data_loader)
            step = int(epoch_f * len(data_loader))
            # we use a per iteration (instead of per epoch) lr scheduler
            if data_iter_step % accum_iter == 0:
                misc.adjust_learning_rate(optimizer, epoch_f, args)
            if not args.long_context:
                result = loss_of_one_batch(
                    batch,
                    model,
                    criterion,
                    accelerator,
                    symmetrize_batch=False,
                    use_amp=bool(args.amp),
                )
            else:
                result = loss_of_one_batch_tbptt(
                    batch,
                    model,
                    criterion,
                    chunk_size=4,
                    loss_scaler=loss_scaler,
                    optimizer=optimizer,
                    accelerator=accelerator,
                    symmetrize_batch=False,
                    use_amp=bool(args.amp),
                )
            loss, loss_details = result["loss"]  # criterion returns two values

            loss_value = float(loss)

            if not math.isfinite(loss_value):
                rank = os.environ.get("RANK", "unknown")
                local_rank = os.environ.get("LOCAL_RANK", "unknown")
                diag_path = f"nonfinite_train_batch_rank{rank}_local{local_rank}.pth"
                print(
                    f"Loss is {loss_value}, stopping training, "
                    f"loss details: {loss_details}. Saving diagnostic batch to {diag_path}",
                    flush=True,
                )

                torch.save(
                    {
                        "batch": batch,
                        "loss_details": loss_details,
                        "loss_value": loss_value,
                        "rank": rank,
                        "local_rank": local_rank,
                    },
                    diag_path,
                )
                raise RuntimeError(
                    f"Non-finite training loss on rank={rank} local_rank={local_rank}; "
                    f"saved diagnostic batch to {diag_path}"
                )

            # with torch.autograd.detect_anomaly(False):
            if not result.get("already_backprop", False):
                loss_scaler(
                    loss,
                    optimizer,
                    parameters=model.parameters(),
                    update_grad=True,
                    clip_grad=1.0,
                )
                optimizer.zero_grad()

            is_metric = batch[0]["is_metric"]
            curr_num_view = len(batch)

            del loss
            tb_vis_img = (data_iter_step + 1) % accum_iter == 0 and (
                (step + 1) % (args.print_img_freq)
            ) == 0
            if not tb_vis_img:
                del batch
            else:
                torch.cuda.empty_cache()

            lr = optimizer.param_groups[0]["lr"]
            
            metric_logger.update(epoch=epoch_f)
            metric_logger.update(lr=lr)
            metric_logger.update(step=step)
            metric_logger.update(loss=loss_value, **loss_details)

            if (data_iter_step + 1) % accum_iter == 0 and (
                (data_iter_step + 1) % (accum_iter * args.print_freq)
            ) == 0:
                loss_value_reduce = accelerator.gather(
                    torch.tensor(loss_value).to(accelerator.device)
                ).mean()  # MUST BE EXECUTED BY ALL NODES

                if log_writer is None:
                    continue
                """ We use epoch_1000x as the x-axis in tensorboard.
                This calibrates different curves when batch size changes.
                """
                epoch_1000x = int(epoch_f * 1000)
                log_writer.add_scalar("train_loss", loss_value_reduce, step)
                log_writer.add_scalar("train_lr", lr, step)
                log_writer.add_scalar("train_iter", epoch_1000x, step)
                for name, val in loss_details.items():
                    if isinstance(val, torch.Tensor):
                        if val.ndim > 0:
                            continue
                        else:
                            val = val.item()
                    if isinstance(val, dict):
                        continue
                    log_writer.add_scalar("train_" + name, val, step)
                    # accelerator.log({f"train_{name}" : val}, 1000*epoch)

            if tb_vis_img:
                if log_writer is None:
                    continue
                with torch.no_grad():
                    depths_self, gt_depths_self = get_render_results(
                        batch, result["pred"], self_view=True
                    )
                    depths_cross, gt_depths_cross = get_render_results(
                        batch, result["pred"], self_view=False
                    )
                    for k in range(len(batch)):
                        loss_details[f"self_pred_depth_{k+1}"] = (
                            depths_self[k].detach().cpu()
                        )
                        loss_details[f"self_gt_depth_{k+1}"] = (
                            gt_depths_self[k].detach().cpu()
                        )
                        loss_details[f"pred_depth_{k+1}"] = (
                            depths_cross[k].detach().cpu()
                        )
                        loss_details[f"gt_depth_{k+1}"] = (
                            gt_depths_cross[k].detach().cpu()
                        )

                # imgs_stacked_dict = get_vis_imgs_new(
                #     loss_details, args.num_imgs_vis, curr_num_view, is_metric=is_metric
                # )
                # for name, imgs_stacked in imgs_stacked_dict.items():
                #     log_writer.add_images(
                #         "train" + "/" + name, imgs_stacked, step, dataformats="HWC"
                #     )
                del batch

        if (
            data_iter_step % int(args.save_freq * len(data_loader)) == 0
            and data_iter_step != 0
            and data_iter_step != len(data_loader) - 1
        ):
            print("saving at step", data_iter_step)
            save_model(epoch - 1, "last", float("inf"))

    # gather the stats from all processes
    metric_logger.synchronize_between_processes(accelerator)
    printer.info("Averaged stats: %s", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def test_one_epoch(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    data_loader: Sized,
    accelerator: Accelerator,
    device: torch.device,
    epoch: int,
    args,
    log_writer=None,
    prefix="test",
    modality_mask=None, # for unified model only 
):
    print(f"modality_mask: {modality_mask}")
    model.eval()
    metric_logger = misc.MetricLogger(delimiter="  ")
    metric_logger.meters = defaultdict(lambda: misc.SmoothedValue(window_size=9**9))
    header = "Test Epoch: [{}]".format(epoch)

    if log_writer is not None:
        printer.info("log_dir: {}".format(log_writer.log_dir))

    if hasattr(data_loader, "dataset") and hasattr(data_loader.dataset, "set_epoch"):
        data_loader.dataset.set_epoch(0)
    if (
        hasattr(data_loader, "batch_sampler")
        and hasattr(data_loader.batch_sampler, "batch_sampler")
        and hasattr(data_loader.batch_sampler.batch_sampler, "set_epoch")
    ):
        data_loader.batch_sampler.batch_sampler.set_epoch(0)

    save_pcd_modes = _resolve_save_pcd_modes(args)
    save_pcd_num_batches = _get_nonnegative_int_arg(args, "save_pcd_num_batches", 1)

    for batch_idx, batch in enumerate(
        metric_logger.log_every(data_loader, args.print_freq, accelerator, header)
    ):

        _apply_eval_mode(batch, modality_mask, batch_idx=batch_idx)
        
        result = loss_of_one_batch(
            batch,
            model,
            criterion,
            accelerator,
            symmetrize_batch=False,
            use_amp=bool(args.amp),
        )

        if accelerator.is_main_process and _should_save_eval_pcd(
            save_pcd_modes,
            save_pcd_num_batches,
            modality_mask,
            batch_idx,
        ):
            viz_dir = os.path.join(
                args.output_dir,
                "viz_clouds",
                f"epoch_{epoch}",
                _safe_path_component(prefix),
            )
            os.makedirs(viz_dir, exist_ok=True)
            _save_eval_pcd_samples(
                batch, result["pred"], viz_dir, modality_mask, batch_idx, args
            )

        loss_value, loss_details = result["loss"]  # criterion returns two values
        metric_logger.update(loss=float(loss_value), **loss_details)


    printer.info("Averaged stats: %s", metric_logger)

    aggs = [("avg", "global_avg"), ("med", "median")]
    # aggs = [("avg", "global_avg")]
    results = {
        f"{k}_{tag}": getattr(meter, attr)
        for k, meter in metric_logger.meters.items()
        for tag, attr in aggs
    }

    if log_writer is not None:
        for name, val in results.items():
            if isinstance(val, torch.Tensor):
                if val.ndim > 0:
                    continue
            if isinstance(val, dict):
                continue
            if modality_mask is not None:
                log_name = f"{prefix}_{name}_{modality_mask}"
            else:
                log_name = f"{prefix}_{name}"
            
            log_writer.add_scalar(f"{log_name}", val, 1000 * epoch)
            # accelerator.log({f"{log_name}" : val}, 1000*epoch)

        depths_self, gt_depths_self = get_render_results(
            batch, result["pred"], self_view=True
        )
        depths_cross, gt_depths_cross = get_render_results(
            batch, result["pred"], self_view=False
        )
        for k in range(len(batch)):
            loss_details[f"self_pred_depth_{k+1}"] = depths_self[k].detach().cpu()
            loss_details[f"self_gt_depth_{k+1}"] = gt_depths_self[k].detach().cpu()
            loss_details[f"pred_depth_{k+1}"] = depths_cross[k].detach().cpu()
            loss_details[f"gt_depth_{k+1}"] = gt_depths_cross[k].detach().cpu()

        # imgs_stacked_dict = get_vis_imgs_new(
        #     loss_details,
        #     args.num_imgs_vis,
        #     args.num_test_views,
        #     is_metric=batch[0]["is_metric"],
        # )
        # for name, imgs_stacked in imgs_stacked_dict.items():
        #     log_writer.add_images(
        #         prefix + "/" + name, imgs_stacked, 1000 * epoch, dataformats="HWC"
        #     )

    del loss_details, loss_value, batch
    torch.cuda.empty_cache()

    return results


def batch_append(original_list, new_list):
    for sublist, new_item in zip(original_list, new_list):
        sublist.append(new_item)
    return original_list


def gen_mask_indicator(img_mask_list, ray_mask_list, num_views, h, w):
    output = []
    for img_mask, ray_mask in zip(img_mask_list, ray_mask_list):
        out = torch.zeros((h, w * num_views, 3))
        for i in range(num_views):
            if img_mask[i] and not ray_mask[i]:
                offset = 0
            elif not img_mask[i] and ray_mask[i]:
                offset = 1
            else:
                offset = 0.5
            out[:, i * w : (i + 1) * w] += offset
        output.append(out)
    return output


def vis_and_cat(
    gt_imgs,
    pred_imgs,
    cross_gt_depths,
    cross_pred_depths,
    self_gt_depths,
    self_pred_depths,
    cross_conf,
    self_conf,
    ray_indicator,
    is_metric,
):
    cross_depth_gt_min = torch.quantile(cross_gt_depths, 0.01).item()
    cross_depth_gt_max = torch.quantile(cross_gt_depths, 0.99).item()
    cross_depth_pred_min = torch.quantile(cross_pred_depths, 0.01).item()
    cross_depth_pred_max = torch.quantile(cross_pred_depths, 0.99).item()
    cross_depth_min = min(cross_depth_gt_min, cross_depth_pred_min)
    cross_depth_max = max(cross_depth_gt_max, cross_depth_pred_max)

    cross_gt_depths_vis = colorize(
        cross_gt_depths,
        range=(
            (cross_depth_min, cross_depth_max)
            if is_metric
            else (cross_depth_gt_min, cross_depth_gt_max)
        ),
        append_cbar=True,
    )
    cross_pred_depths_vis = colorize(
        cross_pred_depths,
        range=(
            (cross_depth_min, cross_depth_max)
            if is_metric
            else (cross_depth_pred_min, cross_depth_pred_max)
        ),
        append_cbar=True,
    )

    self_depth_gt_min = torch.quantile(self_gt_depths, 0.01).item()
    self_depth_gt_max = torch.quantile(self_gt_depths, 0.99).item()
    self_depth_pred_min = torch.quantile(self_pred_depths, 0.01).item()
    self_depth_pred_max = torch.quantile(self_pred_depths, 0.99).item()
    self_depth_min = min(self_depth_gt_min, self_depth_pred_min)
    self_depth_max = max(self_depth_gt_max, self_depth_pred_max)

    self_gt_depths_vis = colorize(
        self_gt_depths,
        range=(
            (self_depth_min, self_depth_max)
            if is_metric
            else (self_depth_gt_min, self_depth_gt_max)
        ),
        append_cbar=True,
    )
    self_pred_depths_vis = colorize(
        self_pred_depths,
        range=(
            (self_depth_min, self_depth_max)
            if is_metric
            else (self_depth_pred_min, self_depth_pred_max)
        ),
        append_cbar=True,
    )
    if len(cross_conf) > 0:
        cross_conf_vis = colorize(cross_conf, append_cbar=True)
    if len(self_conf) > 0:
        self_conf_vis = colorize(self_conf, append_cbar=True)
    gt_imgs_vis = torch.zeros_like(cross_gt_depths_vis)
    gt_imgs_vis[: gt_imgs.shape[0], : gt_imgs.shape[1]] = gt_imgs
    pred_imgs_vis = torch.zeros_like(cross_gt_depths_vis)
    pred_imgs_vis[: pred_imgs.shape[0], : pred_imgs.shape[1]] = pred_imgs
    ray_indicator_vis = torch.cat(
        [
            ray_indicator,
            torch.zeros(
                ray_indicator.shape[0],
                cross_pred_depths_vis.shape[1] - ray_indicator.shape[1],
                3,
            ),
        ],
        dim=1,
    )
    out = torch.cat(
        [
            ray_indicator_vis,
            gt_imgs_vis,
            pred_imgs_vis,
            self_gt_depths_vis,
            self_pred_depths_vis,
            self_conf_vis,
            cross_gt_depths_vis,
            cross_pred_depths_vis,
            cross_conf_vis,
        ],
        dim=0,
    )
    return out


def get_vis_imgs_new(loss_details, num_imgs_vis, num_views, is_metric):
    ret_dict = {}
    gt_img_list = [[] for _ in range(num_imgs_vis)]
    pred_img_list = [[] for _ in range(num_imgs_vis)]

    cross_gt_depth_list = [[] for _ in range(num_imgs_vis)]
    cross_pred_depth_list = [[] for _ in range(num_imgs_vis)]

    self_gt_depth_list = [[] for _ in range(num_imgs_vis)]
    self_pred_depth_list = [[] for _ in range(num_imgs_vis)]

    cross_view_conf_list = [[] for _ in range(num_imgs_vis)]
    self_view_conf_list = [[] for _ in range(num_imgs_vis)]
    cross_view_conf_exits = False
    self_view_conf_exits = False

    img_mask_list = [[] for _ in range(num_imgs_vis)]
    ray_mask_list = [[] for _ in range(num_imgs_vis)]

    if num_views > 30:
        stride = 5
    elif num_views > 20:
        stride = 3
    elif num_views > 10:
        stride = 2
    else:
        stride = 1
    for i in range(0, num_views, stride):
        gt_imgs = 0.5 * (loss_details[f"gt_img{i+1}"] + 1)[:num_imgs_vis].detach().cpu()
        width = gt_imgs.shape[2]
        pred_imgs = (
            0.5 * (loss_details[f"pred_rgb_{i+1}"] + 1)[:num_imgs_vis].detach().cpu()
        )
        gt_img_list = batch_append(gt_img_list, gt_imgs.unbind(dim=0))
        pred_img_list = batch_append(pred_img_list, pred_imgs.unbind(dim=0))

        cross_pred_depths = (
            loss_details[f"pred_depth_{i+1}"][:num_imgs_vis].detach().cpu()
        )
        cross_gt_depths = (
            loss_details[f"gt_depth_{i+1}"]
            .to(gt_imgs.device)[:num_imgs_vis]
            .detach()
            .cpu()
        )
        cross_pred_depth_list = batch_append(
            cross_pred_depth_list, cross_pred_depths.unbind(dim=0)
        )
        cross_gt_depth_list = batch_append(
            cross_gt_depth_list, cross_gt_depths.unbind(dim=0)
        )

        self_gt_depths = (
            loss_details[f"self_gt_depth_{i+1}"][:num_imgs_vis].detach().cpu()
        )
        self_pred_depths = (
            loss_details[f"self_pred_depth_{i+1}"][:num_imgs_vis].detach().cpu()
        )
        self_gt_depth_list = batch_append(
            self_gt_depth_list, self_gt_depths.unbind(dim=0)
        )
        self_pred_depth_list = batch_append(
            self_pred_depth_list, self_pred_depths.unbind(dim=0)
        )

        if f"conf_{i+1}" in loss_details:
            cross_view_conf = loss_details[f"conf_{i+1}"][:num_imgs_vis].detach().cpu()
            cross_view_conf_list = batch_append(
                cross_view_conf_list, cross_view_conf.unbind(dim=0)
            )
            cross_view_conf_exits = True

        if f"self_conf_{i+1}" in loss_details:
            self_view_conf = (
                loss_details[f"self_conf_{i+1}"][:num_imgs_vis].detach().cpu()
            )
            self_view_conf_list = batch_append(
                self_view_conf_list, self_view_conf.unbind(dim=0)
            )
            self_view_conf_exits = True

        img_mask_list = batch_append(
            img_mask_list,
            loss_details[f"img_mask_{i+1}"][:num_imgs_vis].detach().cpu().unbind(dim=0),
        )
        ray_mask_list = batch_append(
            ray_mask_list,
            loss_details[f"ray_mask_{i+1}"][:num_imgs_vis].detach().cpu().unbind(dim=0),
        )

    # each element in the list is [H, num_views * W, (3)], the size of the list is num_imgs_vis
    gt_img_list = [torch.cat(sublist, dim=1) for sublist in gt_img_list]
    pred_img_list = [torch.cat(sublist, dim=1) for sublist in pred_img_list]
    cross_pred_depth_list = [
        torch.cat(sublist, dim=1) for sublist in cross_pred_depth_list
    ]
    cross_gt_depth_list = [torch.cat(sublist, dim=1) for sublist in cross_gt_depth_list]
    self_gt_depth_list = [torch.cat(sublist, dim=1) for sublist in self_gt_depth_list]
    self_pred_depth_list = [
        torch.cat(sublist, dim=1) for sublist in self_pred_depth_list
    ]
    cross_view_conf_list = (
        [torch.cat(sublist, dim=1) for sublist in cross_view_conf_list]
        if cross_view_conf_exits
        else []
    )
    self_view_conf_list = (
        [torch.cat(sublist, dim=1) for sublist in self_view_conf_list]
        if self_view_conf_exits
        else []
    )
    # each elment in the list is [num_views,], the size of the list is num_imgs_vis
    img_mask_list = [torch.stack(sublist, dim=0) for sublist in img_mask_list]
    ray_mask_list = [torch.stack(sublist, dim=0) for sublist in ray_mask_list]

    ray_indicator = gen_mask_indicator(
        img_mask_list, ray_mask_list, len(img_mask_list[0]), 30, width
    )

    for i in range(num_imgs_vis):
        out = vis_and_cat(
            gt_img_list[i],
            pred_img_list[i],
            cross_gt_depth_list[i],
            cross_pred_depth_list[i],
            self_gt_depth_list[i],
            self_pred_depth_list[i],
            cross_view_conf_list[i],
            self_view_conf_list[i],
            ray_indicator[i],
            is_metric[i],
        )
        ret_dict[f"imgs_{i}"] = out
    return ret_dict


@hydra.main(
    version_base=None,
    config_path=str(os.path.dirname(os.path.abspath(__file__))) + "/../config",
    config_name="blind3r_depthenc_512_v64",
)
def run(cfg: OmegaConf):
    OmegaConf.resolve(cfg)
    logdir = pathlib.Path(cfg.logdir)
    logdir.mkdir(parents=True, exist_ok=True)
    train(cfg)


if __name__ == "__main__":
    record(run)()
