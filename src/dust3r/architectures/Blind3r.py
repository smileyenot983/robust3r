"""Robust3R model, configuration, and recurrent memory blocks."""

import os
from collections import OrderedDict
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from math import inf
from typing import Any, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PretrainedConfig
from transformers.file_utils import ModelOutput

import dust3r.utils.path_to_croco  # noqa: F401
from src.croco.models.croco import CroCoNet, CrocoConfig
from dust3r.blocks import Block, DecoderBlock
from dust3r.heads import head_factory
from dust3r.patch_embed import get_patch_embed
from dust3r.utils.misc import (
    fill_default_args,
    freeze_all_params,
    transpose_to_landscape,
)


# Retain the configuration/output names used by saved checkpoint model strings.
@dataclass
class ARCroco3DStereoOutput(ModelOutput):
    """Per-view predictions and inputs returned by Robust3R."""

    ress: Optional[List[Any]] = None
    views: Optional[List[Any]] = None



def strip_module(state_dict):
    """
    Removes the 'module.' prefix from the keys of a state_dict.
    Args:
        state_dict (dict): The original state_dict with possible 'module.' prefixes.
    Returns:
        OrderedDict: A new state_dict with 'module.' prefixes removed.
    """
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith("module.") else k
        new_state_dict[name] = v
    return new_state_dict



class ARCroco3DStereoConfig(PretrainedConfig):
    model_type = "arcroco_3d_stereo"

    def __init__(
        self,
        output_mode="pts3d",
        head_type="linear",  # or dpt
        depth_mode=("exp", -float("inf"), float("inf")),
        conf_mode=("exp", 1, float("inf")),
        pose_mode=("exp", -float("inf"), float("inf")),
        freeze="none",
        landscape_only=True,
        patch_embed_cls="PatchEmbedDust3R",
        ray_enc_depth=2,
        state_size=324,
        local_mem_size=256,
        state_pe="2d",
        state_dec_num_heads=16,
        depth_head=False,
        rgb_head=False,
        pose_conf_head=False,
        pose_head=False,
        fimg_window_size=0,
        fimg_window_detach=True,
        fimg_anchor_size=0,
        fimg_fusion_mode="final",
        fimg_fusion_layer=6,
        fimg_memory_encoder_depth=0,
        predict_ray_dirs=False,
        fimg_plucker_cache_pe=False,
        fimg_plucker_include_frame_idx=True,
        model_update_type="cut3r",
        prior_fusion_mode="additive",
        prior_fusion_layers=None,
        prior_feedback_mode="none",
        prior_feedback_detach_img=False,
        prior_control_scale=1.0,
        prior_embed_dim=256,
        prior_num_heads=8,
        depth_prior_mode="scalar",
        depth_encoder_enabled=False,
        depth_enc_depth=12,
        depth_encoder_input_mode="same_as_prior",
        freeze_depth_encoder=False,
        afg_tau=1.0,
        afg_pose_tau=1.0,
        **croco_kwargs,
    ):
        super().__init__()
        self.output_mode = output_mode
        self.head_type = head_type
        self.depth_mode = depth_mode
        self.conf_mode = conf_mode
        self.pose_mode = pose_mode
        self.freeze = freeze
        self.landscape_only = landscape_only
        self.patch_embed_cls = patch_embed_cls
        self.ray_enc_depth = ray_enc_depth
        self.state_size = state_size
        self.state_pe = state_pe
        self.state_dec_num_heads = state_dec_num_heads
        self.local_mem_size = local_mem_size
        self.depth_head = depth_head
        self.rgb_head = rgb_head
        self.pose_conf_head = pose_conf_head
        self.pose_head = pose_head
        self.fimg_window_size = fimg_window_size
        self.fimg_window_detach = fimg_window_detach
        self.fimg_anchor_size = fimg_anchor_size
        self.fimg_fusion_mode = fimg_fusion_mode
        self.fimg_fusion_layer = fimg_fusion_layer
        self.fimg_memory_encoder_depth = fimg_memory_encoder_depth
        self.predict_ray_dirs = predict_ray_dirs
        self.fimg_plucker_cache_pe = fimg_plucker_cache_pe
        self.fimg_plucker_include_frame_idx = fimg_plucker_include_frame_idx
        self.model_update_type = model_update_type
        self.prior_fusion_mode = prior_fusion_mode
        self.prior_fusion_layers = prior_fusion_layers
        self.prior_feedback_mode = prior_feedback_mode
        self.prior_feedback_detach_img = prior_feedback_detach_img
        self.prior_control_scale = prior_control_scale
        self.prior_embed_dim = prior_embed_dim
        self.prior_num_heads = prior_num_heads
        self.depth_prior_mode = depth_prior_mode
        self.depth_encoder_enabled = depth_encoder_enabled
        self.depth_enc_depth = depth_enc_depth
        self.depth_encoder_input_mode = depth_encoder_input_mode
        self.freeze_depth_encoder = freeze_depth_encoder
        self.afg_tau = afg_tau
        self.afg_pose_tau = afg_pose_tau
        self.croco_kwargs = croco_kwargs



class LocalMemory(nn.Module):
    def __init__(
        self,
        size,
        k_dim,
        v_dim,
        num_heads,
        depth=2,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        norm_mem=True,
        rope=None,
    ) -> None:
        super().__init__()
        self.v_dim = v_dim
        self.proj_q = nn.Linear(k_dim, v_dim)
        self.masked_token = nn.Parameter(
            torch.randn(1, 1, v_dim) * 0.2, requires_grad=True
        )
        self.mem = nn.Parameter(
            torch.randn(1, size, 2 * v_dim) * 0.2, requires_grad=True
        )
        self.write_blocks = nn.ModuleList(
            [
                DecoderBlock(
                    2 * v_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    attn_drop=attn_drop,
                    drop=drop,
                    drop_path=drop_path,
                    act_layer=act_layer,
                    norm_mem=norm_mem,
                    rope=rope,
                )
                for _ in range(depth)
            ]
        )
        self.read_blocks = nn.ModuleList(
            [
                DecoderBlock(
                    2 * v_dim,
                    num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    attn_drop=attn_drop,
                    drop=drop,
                    drop_path=drop_path,
                    act_layer=act_layer,
                    norm_mem=norm_mem,
                    rope=rope,
                )
                for _ in range(depth)
            ]
        )

    def update_mem(self, mem, feat_k, feat_v):
        """
        mem_k: [B, size, C]
        mem_v: [B, size, C]
        feat_k: [B, 1, C]
        feat_v: [B, 1, C]
        """
        feat_k = self.proj_q(feat_k)  # [B, 1, C]
        feat = torch.cat([feat_k, feat_v], dim=-1)
        for blk in self.write_blocks:
            mem, _ = blk(mem, feat, None, None)
        return mem

    def inquire(self, query, mem):
        x = self.proj_q(query)  # [B, 1, C]
        x = torch.cat([x, self.masked_token.expand(x.shape[0], -1, -1)], dim=-1)
        for blk in self.read_blocks:
            x, _ = blk(x, mem, None, None)
        return x[..., -self.v_dim :]



# The high-level contract is:
# - encoder path: RGB only; missing RGB becomes a learned image token.
# - decoder path: pose, intrinsics/rays, and depth enter as optional priors.
# - recurrent state/cache: can read from any available signal, but writes only
#   from dense evidence (RGB or depth).
# The code intentionally keeps some legacy CUT3R/CroCo pieces so pretrained
# checkpoints and shared entry points can still load this architecture.


def matrix_to_rot6d(matrix):
    # Use the first two rotation-matrix columns as a continuous 6D rotation code.
    return matrix[..., :3, :2].contiguous().reshape(*matrix.shape[:-2], 6)

def resolve_absent_prior_presence(fast_inference, prior_presence):
    """Resolve exact-skip branches without inspecting CUDA tensors in Python."""
    if not fast_inference or prior_presence is None:
        return True, True, True
    if len(prior_presence) != 3:
        raise ValueError(
            "_blind3r_prior_presence must contain pose, intrinsics, and depth"
        )
    return tuple(bool(value) for value in prior_presence)

def get_ray_dirs(intrinsics, h, w):
    # Convert camera intrinsics into per-pixel normalized camera-frame rays.
    # These rays are the decoder intrinsics prior; they are not encoder input.
    i, j = torch.meshgrid(torch.arange(w), torch.arange(h), indexing="xy")
    grid = torch.stack([i, j, torch.ones_like(i)], axis=-1).to(intrinsics)
    rd = torch.linalg.inv(intrinsics) @ grid.reshape(-1, 3).T
    b,c,_ = rd.shape
    rd = rd.permute(0,2,1).reshape(b,h,w,c)
    rd = rd / torch.linalg.norm(rd, axis=-1, keepdims=True)
    rd = rd.permute(0,3,1,2)
    return rd

def load_model(model_path, device, verbose=True):
    # Loader used by from_pretrained() for local CUT3R-style checkpoints.
    # It reconstructs the model from the saved Hydra/eval string, then loads
    # weights with Blind3r's tolerant load_state_dict below.
    if verbose:
        print("... loading model from", model_path)
    ckpt = torch.load(model_path, map_location="cpu")
    args = ckpt["args"].model.replace("ManyAR_PatchEmbed", "PatchEmbedDust3R") 
    if "landscape_only" not in args:
        args = args[:-2] + ", landscape_only=False))"
    else:
        args = args.replace(" ", "").replace("landscape_only=True", "landscape_only=False")
    assert "landscape_only=False" in args
    if verbose:
        print(f"instantiating : {args}")
    net = eval(args)
    s = net.load_state_dict(ckpt["model"], strict=False)
    if verbose:
        print(s)
    return net.to(device)

def make_zero_conv(dim):
    """Creates a linear adapter initialized exactly to zero."""
    layer = nn.Linear(dim, dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer

def make_zero_linear(in_dim, out_dim):
    """Creates a zero-initialized linear projection."""
    layer = nn.Linear(in_dim, out_dim)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer

def make_identity_prefuse(dim):
    """Creates a 2D->D projection initialized to pass through the prior half."""
    layer = nn.Linear(2 * dim, dim)
    nn.init.zeros_(layer.bias)
    with torch.no_grad():
        # Keep the image-feedback half at its default init. The feedback
        # projection starts at zero, so behavior is unchanged, but gradients can
        # still flow into that projection through these nonzero weights.
        layer.weight[:, :dim].copy_(torch.eye(dim))
    return layer


class Blind3r(CroCoNet):

    config_class = ARCroco3DStereoConfig
    base_model_prefix = "arcroco3dstereo"
    supports_gradient_checkpointing = True

    def __init__(self, config: ARCroco3DStereoConfig):
        # CroCoNet's constructor calls our _set_patch_embed() and _set_decoder()
        # hooks, so the values below must be initialized before super().__init__.
        self.gradient_checkpointing = False
        self.fixed_input_length = True
        config.croco_kwargs = fill_default_args(
            config.croco_kwargs, CrocoConfig.__init__
        )
        self.config = config
        self.patch_embed_cls = config.patch_embed_cls
        self.croco_args = config.croco_kwargs
        self.dec_embed_dim = self.croco_args["dec_embed_dim"]
        self.prior_embed_dim = int(getattr(config, "prior_embed_dim", 256))
        self.prior_num_heads = int(getattr(config, "prior_num_heads", 8))


        self.prior_feedback_mode = getattr(config, "prior_feedback_mode", "none")
        if self.prior_feedback_mode not in ("none", "encoder_xs", "interleaved_xs"):
            raise ValueError(f"unsupported prior_feedback_mode={self.prior_feedback_mode!r}")
        self.prior_feedback_detach_img = bool(getattr(config, "prior_feedback_detach_img", False))
        self.prior_fusion_mode = getattr(config, "prior_fusion_mode", "additive")

        if self.prior_fusion_mode not in (
            "additive",
            "additive_plucker",
            "additive_plucker_only",
        ):
            raise ValueError(f"unsupported prior_fusion_mode={self.prior_fusion_mode!r}")
        

        self.use_plucker_additive = self.prior_fusion_mode in (
            "additive_plucker",
            "additive_plucker_only",
        )
        self.use_pose_additive = self.prior_fusion_mode not in (
            "additive_plucker_only",
        )
        self.depth_prior_mode = getattr(config, "depth_prior_mode", "scalar")
        if self.depth_prior_mode not in ("scalar", "pointmap"):
            raise ValueError(f"unsupported depth_prior_mode={self.depth_prior_mode!r}")
        self.depth_encoder_enabled = bool(getattr(config, "depth_encoder_enabled", False))
        self.depth_enc_depth = int(getattr(config, "depth_enc_depth", 12))
        self.depth_encoder_input_mode = getattr(config, "depth_encoder_input_mode", "same_as_prior")
        if self.depth_encoder_input_mode not in (
            "same_as_prior",
            "scalar",
            "scalar_metric_scale",
            "pointmap",
            "pointmap_metric_scale",
        ):
            raise ValueError(f"unsupported depth_encoder_input_mode={self.depth_encoder_input_mode!r}")
        self.freeze_depth_encoder = bool(getattr(config, "freeze_depth_encoder", False))

        croco_cfg = CrocoConfig(**self.croco_args)
        super().__init__(croco_cfg)
        self.fast_inference = False
        self.collect_diagnostics = True
        self.inference_phase_profiler = None
        if self.depth_encoder_enabled:
            if self.depth_enc_depth <= 0:
                raise ValueError(f"depth_enc_depth must be positive, got {self.depth_enc_depth}")
            if self.depth_enc_depth > len(self.enc_blocks):
                raise ValueError(
                    f"depth_enc_depth={self.depth_enc_depth} exceeds RGB encoder depth {len(self.enc_blocks)}"
                )
            self.enc_blocks_depth_encoder = nn.ModuleList(
                [deepcopy(block) for block in self.enc_blocks[:self.depth_enc_depth]]
            )
            self.enc_norm_depth_encoder = deepcopy(self.enc_norm)
            self._init_depth_encoder_patch_embed_from_rgb()
        
        # Legacy ray-map encoder modules are kept for state-dict compatibility.
        # Blind3r no longer calls them in the encoder path.
        self.enc_blocks_ray_map = nn.ModuleList([
            Block(self.enc_embed_dim, 16, 4, qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), rope=self.rope)
            for _ in range(config.ray_enc_depth)
        ])
        self.enc_norm_ray_map = nn.LayerNorm(self.enc_embed_dim, eps=1e-6)
        self.dec_num_heads = self.croco_args["dec_num_heads"]
        self.pose_head_flag = config.pose_head
        self.model_update_type = getattr(config, "model_update_type", "cut3r")
        if self.model_update_type not in (
            "cut3r",
            "ttt3r",
            "state_afg_img_ttt3r",
            "state_afg_pose_ttt3r",
        ):
            raise ValueError(f"unsupported model_update_type={self.model_update_type!r}")
        self.afg_tau = float(getattr(config, "afg_tau", 1.0))
        self.afg_pose_tau = float(getattr(config, "afg_pose_tau", self.afg_tau))
        if self.model_update_type == "state_afg_pose_ttt3r" and not self.pose_head_flag:
            raise ValueError(f"{self.model_update_type} requires pose_head=True")
        
        if self.pose_head_flag:
            # Pose token and local memory follow CUT3R's recurrent pose flow:
            # view 0 uses a learned token, later views query memory with RGB
            # image-level features and the previous pose output.
            self.pose_token = nn.Parameter(torch.randn(1, 1, self.dec_embed_dim) * 0.02, requires_grad=True)
            self.pose_retriever = LocalMemory(
                size=config.local_mem_size, k_dim=self.enc_embed_dim, v_dim=self.dec_embed_dim,
                num_heads=self.dec_num_heads, mlp_ratio=4, qkv_bias=True, attn_drop=0.0,
                norm_layer=partial(nn.LayerNorm, eps=1e-6), rope=None,
            )

        # Register tokens are the persistent recurrent state representation.
        self.register_tokens = nn.Embedding(config.state_size, self.enc_embed_dim)
        self.state_size = config.state_size
        self.state_pe = config.state_pe
        
        # the decoder now uses modality-specific missing-prior tokens.
        self.masked_img_token = nn.Parameter(torch.randn(1, self.enc_embed_dim) * 0.02, requires_grad=True)
        self.rgb_modality_embed = nn.Parameter(torch.zeros(1, 1, self.enc_embed_dim), requires_grad=True)
        self.depth_modality_embed = nn.Parameter(torch.zeros(1, 1, self.enc_embed_dim), requires_grad=True)
        self.masked_ray_map_token = nn.Parameter(torch.randn(1, self.enc_embed_dim) * 0.02, requires_grad=True)
        self.masked_depth_prior_token = nn.Parameter(torch.randn(1, 1, self.prior_embed_dim) * 0.02, requires_grad=True)
        self.masked_intrinsics_prior_token = nn.Parameter(torch.randn(1, 1, self.prior_embed_dim) * 0.02, requires_grad=True)
        self.masked_rotation_prior_token = nn.Parameter(torch.randn(1, 1, self.prior_embed_dim) * 0.02, requires_grad=True)
        self.masked_translation_prior_token = nn.Parameter(torch.randn(1, 1, self.prior_embed_dim) * 0.02, requires_grad=True)
        self.masked_depth_scale_prior_token = nn.Parameter(torch.randn(1, 1, self.prior_embed_dim) * 0.02, requires_grad=True)
        self.plucker_status_embeddings = nn.Parameter(
            torch.randn(1, 4, 1, self.prior_embed_dim) * 0.02,
            requires_grad=True,
        )
        self.missing_pose_scale_token = nn.Parameter(
            torch.randn(1, 1, self.prior_embed_dim) * 0.02,
            requires_grad=True,
        )
        self.pseudo_k_log_fx_scale = nn.Parameter(torch.zeros(1), requires_grad=True)
        self.pseudo_k_log_fy_scale = nn.Parameter(torch.zeros(1), requires_grad=True)
        self.pseudo_k_cx_offset = nn.Parameter(torch.zeros(1), requires_grad=True)
        self.pseudo_k_cy_offset = nn.Parameter(torch.zeros(1), requires_grad=True)
        
        # Main decoder predicts the current view; state decoder updates memory.
        # They share the same depth/shape but keep separate parameters.
        self._set_state_decoder(
            self.enc_embed_dim, self.dec_embed_dim, config.state_dec_num_heads, self.dec_depth,
            self.croco_args.get("mlp_ratio", None), self.croco_args.get("norm_layer", None),
            self.croco_args.get("norm_im2_in_dec", None),
        )

        # Downstream heads are standard CUT3R heads. They consume decoder feature
        # snapshots and produce points, confidence, RGB, and/or pose as requested.
        self.set_downstream_head(
            config.output_mode, config.head_type, config.landscape_only, config.depth_mode, config.conf_mode,
            config.pose_mode, config.depth_head, config.rgb_head, config.pose_conf_head, config.pose_head, **self.croco_args,
        )
        self.set_freeze(config.freeze)

        # Decoder-side prior processors. `fuse_layers` now controls only the
        # depth of each prior encoder stack. `prior_fusion_layers` controls how
        # many geometry-prior residuals are injected into image tokens.
        fuse_layers = int(self.croco_args.get("fuse_layers", 1))
        prior_fusion_layers = getattr(config, "prior_fusion_layers", None)
        if prior_fusion_layers is None:
            prior_fusion_layers = fuse_layers
        prior_fusion_layers = int(prior_fusion_layers)
        if fuse_layers < 0:
            raise ValueError(f"fuse_layers must be non-negative, got {fuse_layers}")
        if prior_fusion_layers < 0 or prior_fusion_layers > self.dec_depth:
            raise ValueError(
                f"prior_fusion_layers must be in [0, {self.dec_depth}], "
                f"got {prior_fusion_layers}"
            )
        if self.prior_feedback_mode == "interleaved_xs" and fuse_layers != prior_fusion_layers:
            raise ValueError(
                "prior_feedback_mode='interleaved_xs' requires "
                f"fuse_layers == prior_fusion_layers, got {fuse_layers} and {prior_fusion_layers}"
            )
        self.prior_fusion_layers = prior_fusion_layers


        # create prior encoders for every prior
        self.dec_blocks_rotation = nn.ModuleList([
            Block(self.prior_embed_dim, self.prior_num_heads, mlp_ratio=self.croco_args.get("mlp_ratio", None),
                  qkv_bias=True, norm_layer=self.croco_args.get("norm_layer", None), rope=self.rope)
            for _ in range(fuse_layers)
        ])
        self.dec_blocks_translation = nn.ModuleList([
            Block(self.prior_embed_dim, self.prior_num_heads, mlp_ratio=self.croco_args.get("mlp_ratio", None),
                  qkv_bias=True, norm_layer=self.croco_args.get("norm_layer", None), rope=self.rope)
            for _ in range(fuse_layers)
        ])
        self.dec_blocks_ray_dir = nn.ModuleList([
            Block(self.prior_embed_dim, self.prior_num_heads, mlp_ratio=self.croco_args.get("mlp_ratio", None),
                  qkv_bias=True, norm_layer=self.croco_args.get("norm_layer", None), rope=self.rope)
            for _ in range(fuse_layers)
        ])
        self.dec_blocks_plucker = nn.ModuleList([
            Block(self.prior_embed_dim, self.prior_num_heads, mlp_ratio=self.croco_args.get("mlp_ratio", None),
                  qkv_bias=True, norm_layer=self.croco_args.get("norm_layer", None), rope=self.rope)
            for _ in range(fuse_layers)
        ])
        self.dec_blocks_depth = nn.ModuleList([
            Block(self.prior_embed_dim, self.prior_num_heads, mlp_ratio=self.croco_args.get("mlp_ratio", None),
                  qkv_bias=True, norm_layer=self.croco_args.get("norm_layer", None), rope=self.rope)
            for _ in range(fuse_layers)
        ])

        # create feedback layers
        self.prior_feedback_norm = nn.LayerNorm(self.dec_embed_dim, eps=1e-6)
        self.img_to_rotation_feedback = nn.ModuleList([make_zero_linear(self.dec_embed_dim, self.prior_embed_dim) for _ in range(fuse_layers)])
        self.img_to_translation_feedback = nn.ModuleList([make_zero_linear(self.dec_embed_dim, self.prior_embed_dim) for _ in range(fuse_layers)])
        self.img_to_intrinsics_feedback = nn.ModuleList([make_zero_linear(self.dec_embed_dim, self.prior_embed_dim) for _ in range(fuse_layers)])
        self.img_to_depth_feedback = nn.ModuleList([make_zero_linear(self.dec_embed_dim, self.prior_embed_dim) for _ in range(fuse_layers)])
        self.img_to_plucker_feedback = nn.ModuleList([make_zero_linear(self.dec_embed_dim, self.prior_embed_dim) for _ in range(fuse_layers)])
        self.rotation_xs_prefuse = nn.ModuleList([make_identity_prefuse(self.prior_embed_dim) for _ in range(fuse_layers)])
        self.translation_xs_prefuse = nn.ModuleList([make_identity_prefuse(self.prior_embed_dim) for _ in range(fuse_layers)])
        self.intrinsics_xs_prefuse = nn.ModuleList([make_identity_prefuse(self.prior_embed_dim) for _ in range(fuse_layers)])
        self.depth_xs_prefuse = nn.ModuleList([make_identity_prefuse(self.prior_embed_dim) for _ in range(fuse_layers)])
        self.plucker_xs_prefuse = nn.ModuleList([make_identity_prefuse(self.prior_embed_dim) for _ in range(fuse_layers)])
        self.plucker_prior_norm = nn.LayerNorm(self.prior_embed_dim, eps=1e-6)

        self.rotation_prior_mlp = nn.Sequential(
            nn.Linear(6, self.prior_embed_dim), nn.SiLU(), nn.Linear(self.prior_embed_dim, self.prior_embed_dim)
        )
        self.translation_prior_mlp = nn.Sequential(
            nn.Linear(5, self.prior_embed_dim), nn.SiLU(), nn.Linear(self.prior_embed_dim, self.prior_embed_dim)
        )
        self.depth_scale_prior_mlp = nn.Sequential(
            nn.Linear(2, self.prior_embed_dim), nn.SiLU(), nn.Linear(self.prior_embed_dim, self.prior_embed_dim)
        )
        self.pose_scale_prior_mlp = nn.Sequential(
            nn.Linear(2, self.prior_embed_dim), nn.SiLU(), nn.Linear(self.prior_embed_dim, self.prior_embed_dim)
        )
        self.rotation_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)
        self.translation_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)
        self.intrinsics_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)
        self.depth_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)
        self.depth_scale_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)
        self.plucker_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)
        self.pose_scale_prior_up = nn.Linear(self.prior_embed_dim, self.dec_embed_dim)

        # Zero adapters add prior features into image tokens without changing
        # pretrained behavior at step 0. Training learns the adapter weights.
        self.rotation_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])
        self.translation_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])
        self.intrinsics_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])
        self.depth_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])
        self.depth_scale_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])
        self.plucker_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])
        self.pose_scale_adapters = nn.ModuleList([make_zero_conv(self.dec_embed_dim) for _ in range(prior_fusion_layers)])


    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, **kw):
        # Support both local CUT3R checkpoints and the parent HF-style path.
        if os.path.isfile(pretrained_model_name_or_path):
            return load_model(pretrained_model_name_or_path, device="cpu")
        else:
            try:
                model = super().from_pretrained(pretrained_model_name_or_path, **kw)
            except TypeError as e:
                raise Exception(f"tried to load {pretrained_model_name_or_path} from huggingface, but failed")
            return model
        
    # log1p is for numerical stability
    def normalize_depth(self, depth: torch.Tensor):
        # Normalize each depth map independently so the depth prompt carries
        # relative structure and is less sensitive to global scale. The removed
        # mean depth is returned so it can be provided as log scale, while the
        # depth prompt itself is log-compressed to avoid huge ratios from tiny
        # per-view scales.
        valid_mask = torch.isfinite(depth) & (depth > 0)
        flat_depth = depth.flatten(1)
        flat_valid = valid_mask.flatten(1)
        has_valid_depth = flat_valid.any(dim=1)

        depth_scale = torch.ones(depth.shape[0], device=depth.device, dtype=depth.dtype)
        for batch_idx in range(depth.shape[0]):
            if has_valid_depth[batch_idx]:
                depth_scale[batch_idx] = flat_depth[batch_idx, flat_valid[batch_idx]].mean()

        safe_depth = torch.where(valid_mask, depth, torch.zeros_like(depth))
        depth_normed_raw = safe_depth / depth_scale.clamp_min(1e-8)[:, None, None, None]
        depth_normed = torch.where(
            valid_mask,
            torch.log1p(depth_normed_raw),
            torch.zeros_like(depth),
        )
        return depth_normed, valid_mask.to(depth), depth_scale, has_valid_depth

    def _pseudo_k_ray_dirs(self, batch_size, height, width, device, dtype):
        # Learned centered pinhole fallback for missing intrinsics. The learnable
        # values are image-size relative, so the same parameters work for any H/W.
        y, x = torch.meshgrid(
            torch.arange(height, device=device, dtype=torch.float32),
            torch.arange(width, device=device, dtype=torch.float32),
            indexing="ij",
        )
        base_focal = torch.as_tensor(max(height, width), device=device, dtype=torch.float32)
        fx = base_focal * self.pseudo_k_log_fx_scale.to(device=device, dtype=torch.float32).exp()
        fy = base_focal * self.pseudo_k_log_fy_scale.to(device=device, dtype=torch.float32).exp()
        cx = (width - 1) * 0.5 + width * self.pseudo_k_cx_offset.to(device=device, dtype=torch.float32)
        cy = (height - 1) * 0.5 + height * self.pseudo_k_cy_offset.to(device=device, dtype=torch.float32)

        dirs = torch.stack(
            [
                (x - cx) / fx.clamp_min(1e-6),
                (y - cy) / fy.clamp_min(1e-6),
                torch.ones_like(x),
            ],
            dim=0,
        )
        dirs = F.normalize(dirs, dim=0, eps=1e-6)
        return dirs.to(dtype=dtype).unsqueeze(0).expand(batch_size, -1, -1, -1)

    def _resolved_depth_input_mode(self, mode):
        if mode == "same_as_prior":
            return self.depth_prior_mode
        return mode

    def _depth_input_channels(self, mode):
        mode = self._resolved_depth_input_mode(mode)
        if mode == "scalar_metric_scale":
            return 4
        if mode == "pointmap_metric_scale":
            return 6
        return 4 if mode == "pointmap" else 2

    def _build_depth_input(self, depth, ray_dir, intrinsics_present, mode, translation_scale_known=None):
        mode = self._resolved_depth_input_mode(mode)
        depth_normed, depth_prompt_mask, depth_scale, has_valid_depth = self.normalize_depth(depth.unsqueeze(1))
        batch_size, _, height, width = depth_normed.shape
        device = depth_normed.device
        dtype = depth_normed.dtype

        def append_metric_scale_channels(depth_input):
            if translation_scale_known is None:
                scale_known = torch.zeros_like(has_valid_depth)
            else:
                scale_known = translation_scale_known.to(device=device, dtype=torch.bool).view(batch_size)
            depth_scale_known = has_valid_depth.to(device=device, dtype=torch.bool) & scale_known
            log_depth_scale = torch.where(
                depth_scale_known,
                torch.log(depth_scale.float().clamp_min(1e-6)).to(dtype=dtype, device=device),
                torch.zeros_like(depth_scale, dtype=dtype, device=device),
            )
            log_scale_channel = log_depth_scale.view(batch_size, 1, 1, 1).expand(-1, 1, height, width)
            scale_known_channel = (
                depth_scale_known.to(device=device, dtype=dtype)
                .view(batch_size, 1, 1, 1)
                .expand(-1, 1, height, width)
            )
            depth_input.extend([log_scale_channel, scale_known_channel])

        if mode in ("scalar", "scalar_metric_scale"):
            depth_input = [depth_normed, depth_prompt_mask]
            if mode == "scalar_metric_scale":
                append_metric_scale_channels(depth_input)
            return torch.cat(depth_input, dim=1), depth_prompt_mask, depth_scale, has_valid_depth

        if ray_dir.ndim != 4:
            raise ValueError(f"ray_dir must have shape [B,3,H,W] or [B,H,W,3], got {ray_dir.shape}")
        ray_dir = ray_dir.to(device=device, dtype=dtype)
        if ray_dir.shape[1] == 3:
            pass
        elif ray_dir.shape[-1] == 3:
            ray_dir = ray_dir.permute(0, 3, 1, 2).contiguous()
        else:
            raise ValueError(f"ray_dir must have 3 channels, got {ray_dir.shape}")
        if ray_dir.shape[0] != batch_size or ray_dir.shape[-2:] != (height, width):
            raise ValueError(
                "ray_dir/depth shape mismatch: "
                f"ray_dir={ray_dir.shape}, depth={depth_normed.shape}"
            )

        true_local_dirs = F.normalize(ray_dir, dim=1, eps=1e-6)
        pseudo_local_dirs = self._pseudo_k_ray_dirs(batch_size, height, width, device, dtype)
        intr_mask = intrinsics_present.to(device=device, dtype=torch.bool).view(batch_size, 1, 1, 1)
        local_dirs = torch.where(intr_mask, true_local_dirs, pseudo_local_dirs)

        ray_z = local_dirs[:, 2:3]
        ray_z_safe = torch.where(ray_z.abs() < 1e-6, torch.full_like(ray_z, 1e-6), ray_z)
        ray_z1 = local_dirs / ray_z_safe
        pointmap_normed = depth_normed * ray_z1
        valid_mask = depth_prompt_mask.to(dtype=torch.bool)
        pointmap_normed = torch.where(valid_mask, pointmap_normed, torch.zeros_like(pointmap_normed))
        depth_input = [pointmap_normed, depth_prompt_mask]
        if mode == "pointmap_metric_scale":
            append_metric_scale_channels(depth_input)
        return torch.cat(depth_input, dim=1), depth_prompt_mask, depth_scale, has_valid_depth

    def _build_depth_prior_input(self, depth, ray_dir, intrinsics_present):
        return self._build_depth_input(depth, ray_dir, intrinsics_present, self.depth_prior_mode)

    def _translation_scale_parts(self, camera_pose, translation_scale_known):
        translation = camera_pose[:, :3, 3]
        translation_norm = torch.linalg.norm(translation.float(), dim=-1, keepdim=True).to(camera_pose)
        baseline_present = translation_norm > 1e-6
        metric_scale_known = (
            translation_scale_known.to(device=camera_pose.device, dtype=torch.bool).view(-1, 1)
            & baseline_present
        )
        translation_dir = torch.where(
            baseline_present,
            translation / translation_norm.clamp_min(1e-6),
            torch.zeros_like(translation),
        )
        log_translation_norm = torch.where(
            metric_scale_known,
            torch.log(translation_norm.float().clamp_min(1e-6)).to(camera_pose),
            torch.zeros_like(translation_norm),
        )
        return translation_dir, log_translation_norm, metric_scale_known.to(camera_pose), translation_norm

    def _build_plucker_prior(
        self,
        camera_pose,
        ray_dir,
        pose_present,
        intrinsics_present,
        translation_scale_known,
        true_shape=None,
        collect_stats=True,
    ):
        batch_size, _, height, width = ray_dir.shape
        device = ray_dir.device
        dtype = ray_dir.dtype

        true_local_dirs = F.normalize(ray_dir.to(device=device, dtype=dtype), dim=1, eps=1e-6)
        pseudo_local_dirs = self._pseudo_k_ray_dirs(batch_size, height, width, device, dtype)
        intr_mask = intrinsics_present.to(device=device, dtype=torch.bool).view(batch_size, 1, 1, 1)
        local_dirs = torch.where(intr_mask, true_local_dirs, pseudo_local_dirs)

        pose = camera_pose.to(device=device, dtype=dtype)
        rotation = pose[:, :3, :3]
        translation_dir, log_translation_norm, metric_scale_known, translation_norm = self._translation_scale_parts(
            pose,
            translation_scale_known,
        )

        posed_dirs = torch.einsum("bij,bjhw->bihw", rotation, local_dirs)
        posed_dirs = F.normalize(posed_dirs, dim=1, eps=1e-6)
        posed_moments = torch.cross(
            translation_dir[:, :, None, None].expand_as(posed_dirs),
            posed_dirs,
            dim=1,
        )

        pose_mask = pose_present.to(device=device, dtype=torch.bool).view(batch_size, 1, 1, 1)
        directions = torch.where(pose_mask, posed_dirs, local_dirs)
        moments = torch.where(pose_mask, posed_moments, torch.zeros_like(posed_moments))
        plucker = torch.cat([directions, moments], dim=1)

        feat_plucker, _ = self.patch_embed_plucker_prior(plucker, true_shape=true_shape)
        case_idx = torch.full((batch_size,), 3, device=device, dtype=torch.long)
        pose_flat = pose_present.to(device=device, dtype=torch.bool).view(batch_size)
        intr_flat = intrinsics_present.to(device=device, dtype=torch.bool).view(batch_size)
        case_idx[pose_flat & intr_flat] = 0
        case_idx[pose_flat & ~intr_flat] = 1
        case_idx[~pose_flat & intr_flat] = 2
        
        status = self.plucker_status_embeddings[0, case_idx].to(dtype=feat_plucker.dtype)
        feat_plucker = self.plucker_prior_norm(feat_plucker + status)

        pose_scale_input = torch.cat([log_translation_norm, metric_scale_known], dim=-1)
        pose_scale_token = self.pose_scale_prior_mlp(pose_scale_input)
        pose_scale_token = pose_scale_token[:, None, :]
        pose_scale_token = torch.where(
            pose_present.to(device=device, dtype=torch.bool).view(batch_size, 1, 1),
            pose_scale_token,
            self.missing_pose_scale_token.to(device=device, dtype=pose_scale_token.dtype).expand(batch_size, -1, -1),
        )

        stats = None
        if collect_stats:
            stats = {
                "plucker_d_norm": directions.detach().float().norm(dim=1).flatten(1).mean(dim=1),
                "plucker_m_norm": moments.detach().float().norm(dim=1).flatten(1).mean(dim=1),
                "plucker_m_max": moments.detach().float().norm(dim=1).flatten(1).amax(dim=1),
                "pose_scale_token_norm": pose_scale_token.detach().float().norm(dim=-1).mean(dim=1),
            }
        return feat_plucker, pose_scale_token, stats

    def _get_image_tokens_from_final_dec(self, dec):
        """
        dec[-1] is the final decoder output.
        If pose_head_flag=True, token 0 is pose token and 1: are image tokens.
        """
        token_start = 1 if self.pose_head_flag else 0
        return dec[-1][:, token_start:, :], token_start

    def _set_patch_embed(self, img_size=224, patch_size=16, enc_embed_dim=768):
        # Patch embedders for the modalities Blind3r may need. RGB goes through
        # the inherited encoder; intrinsics rays and depth are embedded for the
        # decoder prior stream.
        self.patch_embed = get_patch_embed(self.patch_embed_cls, img_size, patch_size, enc_embed_dim, in_chans=3)
        self.patch_embed_ray_map = get_patch_embed(self.patch_embed_cls, img_size, patch_size, enc_embed_dim, in_chans=3)
        self.patch_embed_ray_pose = get_patch_embed(self.patch_embed_cls, img_size, patch_size, self.prior_embed_dim, in_chans=3)
        self.patch_embed_ray_intr = get_patch_embed(self.patch_embed_cls, img_size, patch_size, self.prior_embed_dim, in_chans=3)
        self.patch_embed_plucker_prior = get_patch_embed(self.patch_embed_cls, img_size, patch_size, self.prior_embed_dim, in_chans=6)
        depth_in_chans = 4 if self.depth_prior_mode == "pointmap" else 2
        self.patch_embed_depth = get_patch_embed(self.patch_embed_cls, img_size, patch_size, self.prior_embed_dim, in_chans=depth_in_chans)
        if getattr(self, "depth_encoder_enabled", False):
            depth_encoder_in_chans = self._depth_input_channels(self.depth_encoder_input_mode)
            self.patch_embed_depth_encoder = get_patch_embed(
                self.patch_embed_cls,
                img_size,
                patch_size,
                enc_embed_dim,
                in_chans=depth_encoder_in_chans,
            )

    def _init_depth_encoder_patch_embed_from_rgb(self):
        rgb_proj = getattr(self.patch_embed, "proj", None)
        depth_proj = getattr(self.patch_embed_depth_encoder, "proj", None)
        if rgb_proj is None or depth_proj is None:
            return
        with torch.no_grad():
            rgb_weight = rgb_proj.weight
            in_chans = depth_proj.weight.shape[1]
            depth_weight = rgb_weight.mean(dim=1, keepdim=True).repeat(1, in_chans, 1, 1)
            depth_weight = depth_weight * (rgb_weight.shape[1] / float(in_chans))
            depth_proj.weight.copy_(depth_weight)
            if rgb_proj.bias is not None and depth_proj.bias is not None:
                depth_proj.bias.copy_(rgb_proj.bias)

    def _set_decoder(self, enc_embed_dim, dec_embed_dim, dec_num_heads, dec_depth, mlp_ratio, norm_layer, norm_im2_in_dec):
        # Main image decoder inherited from CUT3R: attends current view tokens
        # against recurrent state tokens at every layer.
        self.dec_depth = dec_depth
        self.dec_embed_dim = dec_embed_dim
        self.decoder_embed = nn.Linear(enc_embed_dim, dec_embed_dim, bias=True)
        self.dec_blocks = nn.ModuleList([
            DecoderBlock(dec_embed_dim, dec_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True,
                              norm_layer=norm_layer, norm_mem=norm_im2_in_dec, rope=self.rope)
            for _ in range(dec_depth)
        ])
        self.dec_norm = norm_layer(dec_embed_dim)

    def _set_state_decoder(self, enc_embed_dim, dec_embed_dim, dec_num_heads, dec_depth, mlp_ratio, norm_layer, norm_im2_in_dec):
        # Separate decoder for updating the recurrent state from the current
        # view. Keeping this separate avoids overwriting the image decoder path.
        self.dec_embed_dim_state = dec_embed_dim
        self.decoder_embed_state = nn.Linear(enc_embed_dim, dec_embed_dim, bias=True)
        self.dec_blocks_state = nn.ModuleList([
            DecoderBlock(dec_embed_dim, dec_num_heads, mlp_ratio=mlp_ratio, qkv_bias=True, 
                         norm_layer=norm_layer, norm_mem=norm_im2_in_dec, rope=self.rope)
            for _ in range(dec_depth)
        ])
        self.dec_norm_state = norm_layer(dec_embed_dim)

    def load_state_dict(self, ckpt, **kw):
        # Be permissive when loading older CUT3R checkpoints:
        # - strip DDP's "module." prefix,
        # - clone dec_blocks weights into dec_blocks_state if absent,
        # - initialize new depth-encoder weights from RGB encoder weights,
        # - fall back to only matching shapes for newly introduced modules.
        if all(k.startswith("module") for k in ckpt):
            ckpt = strip_module(ckpt)
        new_ckpt = dict(ckpt)
        if not any(k.startswith("dec_blocks_state") for k in ckpt):
            for key, value in ckpt.items():
                if key.startswith("dec_blocks"):
                    new_ckpt[key.replace("dec_blocks", "dec_blocks_state")] = value
        if self.depth_encoder_enabled:
            self._populate_depth_encoder_ckpt_from_rgb(new_ckpt)

        try:
            return super().load_state_dict(new_ckpt, **kw)
        except:
            try:
                new_new_ckpt = {
                    k: v for k, v in new_ckpt.items()
                    if not k.startswith("dec_blocks") and not k.startswith("dec_norm") and not k.startswith("decoder_embed")
                }
                return super().load_state_dict(new_new_ckpt, **kw)
            except:
                new_new_ckpt = {}
                for key in new_ckpt:
                    if key in self.state_dict() and new_ckpt[key].size() == self.state_dict()[key].size():
                        new_new_ckpt[key] = new_ckpt[key]
                return super().load_state_dict(new_new_ckpt, **kw)

    def _populate_depth_encoder_ckpt_from_rgb(self, ckpt):
        state = self.state_dict()
        for key, value in list(ckpt.items()):
            if not key.startswith("enc_blocks."):
                continue
            parts = key.split(".")
            if len(parts) < 3:
                continue
            try:
                block_idx = int(parts[1])
            except ValueError:
                continue
            if block_idx >= self.depth_enc_depth:
                continue
            depth_key = key.replace("enc_blocks.", "enc_blocks_depth_encoder.", 1)
            if depth_key not in ckpt and depth_key in state and state[depth_key].shape == value.shape:
                ckpt[depth_key] = value

        for key, value in list(ckpt.items()):
            if not key.startswith("enc_norm."):
                continue
            depth_key = key.replace("enc_norm.", "enc_norm_depth_encoder.", 1)
            if depth_key not in ckpt and depth_key in state and state[depth_key].shape == value.shape:
                ckpt[depth_key] = value

        rgb_weight = ckpt.get("patch_embed.proj.weight")
        depth_weight_key = "patch_embed_depth_encoder.proj.weight"
        if rgb_weight is not None and depth_weight_key not in ckpt and depth_weight_key in state:
            target = state[depth_weight_key]
            if rgb_weight.ndim == 4 and target.ndim == 4 and rgb_weight.shape[0] == target.shape[0]:
                in_chans = target.shape[1]
                depth_weight = rgb_weight.mean(dim=1, keepdim=True).repeat(1, in_chans, 1, 1)
                ckpt[depth_weight_key] = depth_weight * (rgb_weight.shape[1] / float(in_chans))

        rgb_bias = ckpt.get("patch_embed.proj.bias")
        depth_bias_key = "patch_embed_depth_encoder.proj.bias"
        if (
            rgb_bias is not None
            and depth_bias_key not in ckpt
            and depth_bias_key in state
            and state[depth_bias_key].shape == rgb_bias.shape
        ):
            ckpt[depth_bias_key] = rgb_bias

    def set_freeze(self, freeze):
        # Freeze policies mirror the other CUT3R variants. Prior adapters are
        # intentionally left trainable unless a broader policy freezes them via
        # the normal PyTorch parameter groups.
        self.freeze = freeze
        to_be_frozen = {
            "none": [],
            "encoder": [self.patch_embed, self.patch_embed_ray_map, self.masked_ray_map_token,
                        self.enc_blocks, self.enc_blocks_ray_map, self.enc_norm, self.enc_norm_ray_map],
            "encoder_and_head": [self.patch_embed, self.patch_embed_ray_map, self.masked_img_token, self.masked_ray_map_token, 
                                 self.enc_blocks, self.enc_blocks_ray_map, self.enc_norm, self.enc_norm_ray_map, self.downstream_head],
            "encoder_and_decoder": [self.patch_embed, self.patch_embed_ray_map, self.masked_img_token, self.masked_ray_map_token, 
                                    self.enc_blocks, self.enc_blocks_ray_map, self.enc_norm, self.enc_norm_ray_map, self.dec_blocks, 
                                    self.dec_blocks_state, self.pose_retriever, self.pose_token, self.register_tokens, 
                                    self.decoder_embed_state, self.decoder_embed, self.dec_norm, self.dec_norm_state],
            "decoder": [self.dec_blocks, self.dec_blocks_state, self.pose_retriever, self.pose_token],
        }
        if self.freeze_depth_encoder and self.depth_encoder_enabled:
            to_be_frozen["encoder"].extend([
                self.patch_embed_depth_encoder,
                self.enc_blocks_depth_encoder,
                self.enc_norm_depth_encoder,
                self.depth_modality_embed,
            ])
            to_be_frozen["encoder_and_head"].extend([
                self.patch_embed_depth_encoder,
                self.enc_blocks_depth_encoder,
                self.enc_norm_depth_encoder,
                self.depth_modality_embed,
            ])
            to_be_frozen["encoder_and_decoder"].extend([
                self.patch_embed_depth_encoder,
                self.enc_blocks_depth_encoder,
                self.enc_norm_depth_encoder,
                self.depth_modality_embed,
            ])
        freeze_all_params(to_be_frozen.get(freeze, []))

    def _set_prediction_head(self, *args, **kwargs):
        # CroCoNet expects this hook, but CUT3R uses set_downstream_head()
        # instead, so this remains intentionally empty.
        return

    def set_downstream_head(self, output_mode, head_type, landscape_only, depth_mode, conf_mode, pose_mode, depth_head, rgb_head, pose_conf_head, pose_head, patch_size, img_size, **kw):
        assert (img_size[0] % patch_size == 0 and img_size[1] % patch_size == 0)
        # The head constructors read these modes back from the model object.
        self.output_mode = output_mode
        self.head_type = head_type
        self.depth_mode = depth_mode
        self.conf_mode = conf_mode
        self.pose_mode = pose_mode
        self.downstream_head = head_factory(head_type, output_mode, self, has_conf=bool(conf_mode), has_depth=bool(depth_head), has_rgb=bool(rgb_head), has_pose_conf=bool(pose_conf_head), has_pose=bool(pose_head))
        self.head = transpose_to_landscape(self.downstream_head, activate=landscape_only)

    def _encode_image(self, image, true_shape):
        # Standard CroCo/CUT3R RGB encoder. Blind3r calls this only for samples
        # whose img_mask is true.
        x, pos = self.patch_embed(image, true_shape=true_shape)
        for blk in self.enc_blocks:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, pos, use_reentrant=False)
            else:
                x = blk(x, pos)
        x = self.enc_norm(x)
        return [x], pos, None

    def _encode_depth_image(self, depth, ray_dir, intrinsics_present, true_shape, translation_scale_known=None):
        depth_input, _, _, _ = self._build_depth_input(
            depth,
            ray_dir,
            intrinsics_present,
            self.depth_encoder_input_mode,
            translation_scale_known=translation_scale_known,
        )
        x, pos = self.patch_embed_depth_encoder(depth_input, true_shape=true_shape)
        for blk in self.enc_blocks_depth_encoder:
            if self.gradient_checkpointing and self.training:
                x = checkpoint(blk, x, pos, use_reentrant=False)
            else:
                x = blk(x, pos)
        x = self.enc_norm_depth_encoder(x)
        return [x], pos, None

    def _encode_state(self, image_tokens, image_pos):
        # Build the initial recurrent state from learned register tokens. The
        # image token arguments are used only for batch size/device/position dtype.
        batch_size = image_tokens.shape[0]
        state_feat = self.register_tokens(torch.arange(self.state_size, device=image_pos.device))
        state_pos = None
        if self.state_pe == "1d":
            state_pos = torch.tensor([[i, i] for i in range(self.state_size)], dtype=image_pos.dtype, device=image_pos.device)[None].expand(batch_size, -1, -1).contiguous()
        elif self.state_pe == "2d":
            width = int(self.state_size**0.5)
            width = width + 1 if width % 2 == 1 else width
            state_pos = torch.tensor([[i // width, i % width] for i in range(self.state_size)], dtype=image_pos.dtype, device=image_pos.device)[None].expand(batch_size, -1, -1).contiguous()
        state_feat = state_feat[None].expand(batch_size, -1, -1)
        return state_feat, state_pos, None

    def _phase(self, name):
        profiler = getattr(self, "inference_phase_profiler", None)
        if profiler is None:
            return nullcontext()
        return profiler.phase(name)

    def _collect_inference_diagnostics(self):
        return bool(getattr(self, "collect_diagnostics", True)) and not bool(
            getattr(self, "fast_inference", False)
        )

    def _ray_dirs_for_views(self, views):
        if not views:
            return ()
        height, width = views[0]["img"].shape[-2:]
        intrinsics = torch.stack(
            [view["camera_intrinsics_noised"] for view in views], dim=0
        )
        num_views, batch_size = intrinsics.shape[:2]
        flat = get_ray_dirs(
            intrinsics.reshape(num_views * batch_size, 3, 3),
            height,
            width,
        )
        return flat.reshape(num_views, batch_size, 3, height, width).unbind(0)

    def _encode_views(self, views, img_mask=None, ray_mask=None, ray_dirs=None):
        # Blind3r encodes RGB when available. If RGB is missing and depth is
        # available, an optional depth encoder supplies image-stream tokens.
        # `ray_mask` stays in the batch for legacy code but is ignored here.
        device = views[0]["img"].device
        batch_size = views[0]["img"].shape[0]
        if img_mask is None:
            img_mask = torch.stack([view["img_mask"] for view in views], dim=0)
            if getattr(self, "raymap_only", False):
                img_mask[1:, :].fill_(False)
            elif getattr(self, "rgb_only", False):
                img_mask[1:, :].fill_(True)

        imgs = torch.stack([view["img"] for view in views], dim=0)
        depth_maps = torch.stack([view["depthmap_noised"] for view in views], dim=0)
        intrinsics = torch.stack([view["camera_intrinsics_noised"] for view in views], dim=0)
        intrinsics_present = torch.stack([view["intrinsics_present"] for view in views], dim=0)
        depth_present = torch.stack([view["depth_present"] for view in views], dim=0)
        translation_scale_known = torch.stack([view["is_metric"] for view in views], dim=0)

        shapes = []
        for view in views:
            if "true_shape" in view:
                shapes.append(view["true_shape"])
            else:
                shape = torch.tensor(view["img"].shape[-2:], device=device)
                shapes.append(shape.unsqueeze(0).repeat(batch_size, 1))
        shapes = torch.stack(shapes, dim=0).to(imgs.device)
        imgs = imgs.view(-1, *imgs.shape[2:])
        depth_maps = depth_maps.view(-1, *depth_maps.shape[2:])
        intrinsics = intrinsics.view(-1, *intrinsics.shape[2:])
        intrinsics_present = intrinsics_present.view(-1).bool()
        depth_present = depth_present.view(-1).bool()
        translation_scale_known = translation_scale_known.view(-1).bool()
        shapes = shapes.view(-1, 2)

        img_masks_flat = img_mask.view(-1).bool()
        depth_encoder_masks_flat = (~img_masks_flat) & depth_present
        if not self.depth_encoder_enabled:
            depth_encoder_masks_flat = torch.zeros_like(depth_encoder_masks_flat)

        # Encode only real RGB samples. Missing-RGB samples are filled with a
        # learned token or depth-encoder tokens below.
        selected_imgs = imgs[img_masks_flat]
        selected_shapes = shapes[img_masks_flat]

        # pass images through the encoder.
        if selected_imgs.size(0) > 0:
            img_out, img_pos, _ = self._encode_image(selected_imgs, selected_shapes)
            img_out = [o + self.rgb_modality_embed.to(device=o.device, dtype=o.dtype) for o in img_out]
            pos_template = img_pos[:1]
        else:
            # Derive token shapes without introducing real RGB evidence.
            img_out, pos_template, _ = self._encode_image(imgs[:1] * 0, shapes[:1])
            img_out = [o[:0] for o in img_out]
            img_pos = pos_template[:0]

        depth_out = None
        depth_pos = None
        if self.depth_encoder_enabled and depth_encoder_masks_flat.any():
            selected_depth = depth_maps[depth_encoder_masks_flat]
            selected_shapes_depth = shapes[depth_encoder_masks_flat]
            selected_intrinsics = intrinsics[depth_encoder_masks_flat]
            selected_intrinsics_present = intrinsics_present[depth_encoder_masks_flat]
            selected_translation_scale_known = translation_scale_known[depth_encoder_masks_flat]
            if ray_dirs is None:
                selected_ray_dirs = get_ray_dirs(
                    selected_intrinsics,
                    selected_depth.shape[-2],
                    selected_depth.shape[-1],
                )
            else:
                flat_ray_dirs = torch.stack(list(ray_dirs), dim=0).reshape(
                    len(views) * batch_size,
                    3,
                    selected_depth.shape[-2],
                    selected_depth.shape[-1],
                )
                selected_ray_dirs = flat_ray_dirs[depth_encoder_masks_flat]
            depth_out, depth_pos, _ = self._encode_depth_image(
                selected_depth,
                selected_ray_dirs,
                selected_intrinsics_present,
                selected_shapes_depth,
                translation_scale_known=selected_translation_scale_known,
            )
            depth_out = [
                o + self.depth_modality_embed.to(device=o.device, dtype=o.dtype)
                for o in depth_out
            ]

        full_out = [
            torch.zeros(
                len(views) * batch_size,
                *img_out[0].shape[1:],
                device=imgs.device,
                dtype=img_out[0].dtype,
            )
            for _ in range(len(img_out))
        ]
        full_pos = pos_template.expand(len(views) * batch_size, -1, -1).clone()
        for i in range(len(img_out)):
            full_out[i][img_masks_flat] += img_out[i]
            if depth_out is not None:
                full_out[i][depth_encoder_masks_flat] += depth_out[i]
            missing_token_mask = (~img_masks_flat) & (~depth_encoder_masks_flat)
            # Samples with neither RGB nor depth use a learned token with the
            # same token shape as an encoded image.
            full_out[i][missing_token_mask] += self.masked_img_token
        full_pos[img_masks_flat] = img_pos
        if depth_pos is not None:
            full_pos[depth_encoder_masks_flat] = depth_pos

        return (
            shapes.chunk(len(views), dim=0),
            [out.chunk(len(views), dim=0) for out in full_out],
            full_pos.chunk(len(views), dim=0),
        )

    def _encode_pose_priors(self, camera_pose, n_tokens, translation_scale_known):
        # Pose is converted into per-token decoder features: rotation as 6D,
        # translation as direction plus log-baseline magnitude.
        rotation = camera_pose[:, :3, :3]
        translation_dir, log_translation_norm, metric_scale_known, _ = self._translation_scale_parts(
            camera_pose,
            translation_scale_known,
        )

        rotation_feat = self.rotation_prior_mlp(matrix_to_rot6d(rotation))
        translation_input = torch.cat([translation_dir, log_translation_norm, metric_scale_known], dim=-1)
        translation_feat = self.translation_prior_mlp(translation_input)
        return (
            rotation_feat[:, None, :].expand(-1, n_tokens, -1),
            translation_feat[:, None, :].expand(-1, n_tokens, -1),
            rotation_feat,
            translation_feat,
        )

    def _compute_read_write_masks(self, view):
        """
        Split frame usage into:
        - can_read: this frame can use memory/context for prediction.
        - can_write: this frame contains dense evidence and can update recurrent state/cache.

        Design:
        - RGB and depth are evidence -> read + write.
        - pose+intrinsics are view/query signals -> read only.
        - pose-only / intrinsics-only are not dense evidence -> no write.
        """
        img_present = view["img_mask"].bool()
        pose_present = view["pose_present"].bool()
        intr_present = view["intrinsics_present"].bool()
        depth_present = view["depth_present"].bool()

        prior_present = pose_present | intr_present | depth_present
        usable_input = img_present | prior_present

        # Strict read rule: either dense evidence exists, or pose+K define a view/frustum.
        can_read = img_present | depth_present | pose_present | intr_present

        # Conservative write rule: only dense observations update recurrent state/cache.
        can_write = img_present | depth_present

        update = view.get("update", None)
        update_requested = update.bool() if update is not None else torch.ones_like(img_present)

        read_mask_bool = can_read & update_requested
        write_mask_bool = can_write & update_requested

        return {
            "img_present": img_present,
            "pose_present": pose_present,
            "intrinsics_present": intr_present,
            "depth_present": depth_present,
            "prior_present": prior_present,
            "usable_input": usable_input,
            "can_read": can_read,
            "can_write": can_write,
            "update_requested": update_requested,
            "read_mask_bool": read_mask_bool,
            "write_mask_bool": write_mask_bool,
        }

    def _decoder(
        self, f_state, pos_state, f_img, pos_img, f_pose, pos_pose, pose_present, intrinsics_present, 
        depth_present, camera_pose=None, ray_dir=None, depth=None, extra_true_shape=None, **kwargs
    ):
        # One recurrent decoding step for a single view. It updates state tokens
        # and produces decoder features for the downstream prediction head.
        n_image_tokens = f_img.shape[1]
        final_output = [(f_state, f_img)]
        f_img = self.decoder_embed(f_img)
        pos_img_original = pos_img

        if self.pose_head_flag:
            # The pose token is prepended only inside the decoder. `token_start`
            # keeps prior adapters aligned to image tokens, not the pose token.
            f_img = torch.cat([f_pose, f_img], dim=1)
            pos_img = torch.cat([pos_pose, pos_img], dim=1)

        token_start = 1 if self.pose_head_flag else 0
        fimg_cache = kwargs.get("fimg_cache", None)
        read_mask_bool = kwargs.get("read_mask_bool", None)
        return_state_cross_attn = bool(kwargs.get("return_state_cross_attn", False))
        collect_diagnostics = self._collect_inference_diagnostics()
        prior_presence = kwargs.get("prior_presence")
        pose_any, intrinsics_any, depth_any = resolve_absent_prior_presence(
            getattr(self, "fast_inference", False), prior_presence
        )
        complete_geometry_any = pose_any and intrinsics_any
        state_cross_attn_logits = []
        current_fimg_tokens = None

        # Geometry priors are decoder inputs only. RGB has already been encoded;
        # intrinsics become ray directions, pose becomes pose tokens, and depth
        # becomes a normalized dense prompt.
        feat_intr = None
        if intrinsics_any:
            feat_intr, _ = self.patch_embed_ray_intr(ray_dir, true_shape=extra_true_shape)
        translation_scale_known = kwargs.get("translation_scale_known", torch.ones(f_img.shape[0]))
        feat_rotation = None
        feat_translation = None
        if self.use_pose_additive and pose_any:
            feat_rotation, feat_translation, _, _ = self._encode_pose_priors(
                camera_pose, n_image_tokens, translation_scale_known
            )
    
        feat_depth = None
        depth_scale_feat = None
        if depth_any:
            depth_prior_input, _, depth_scale, has_valid_depth = self._build_depth_prior_input(
                depth,
                ray_dir,
                intrinsics_present,
            )
            feat_depth, _ = self.patch_embed_depth(depth_prior_input, true_shape=extra_true_shape)
            depth_scale_known = (
                depth_present.to(device=depth_scale.device, dtype=torch.bool).view(-1)
                & has_valid_depth.to(device=depth_scale.device, dtype=torch.bool).view(-1)
                & translation_scale_known.to(device=depth_scale.device, dtype=torch.bool).view(-1)
            )
            log_depth_scale = torch.where(
                depth_scale_known,
                torch.log(depth_scale.float().clamp_min(1e-6)).to(depth_scale),
                torch.zeros_like(depth_scale),
            )
            depth_scale_input = torch.cat(
                [log_depth_scale[:, None], depth_scale_known.to(f_img)[:, None]],
                dim=-1,
            )
            depth_scale_feat = self.depth_scale_prior_mlp(depth_scale_input)
            depth_scale_feat = depth_scale_feat[:, None, :].expand(-1, n_image_tokens, -1)

        plucker_feat = None
        pose_scale_global_feat = None
        plucker_stats = None
        if self.use_plucker_additive and complete_geometry_any:
            plucker_feat, pose_scale_global_feat, plucker_stats = self._build_plucker_prior(
                camera_pose,
                ray_dir,
                pose_present,
                intrinsics_present,
                translation_scale_known,
                true_shape=extra_true_shape,
                collect_stats=collect_diagnostics,
            )

        # Prior streams are native prior_embed_dim here. They are up-projected
        # to dec_embed_dim only at the adapter/fusion boundary below.

        img_feedback_context = None
        if self.prior_feedback_mode == "encoder_xs":
            img_feedback_context = self.prior_feedback_norm(f_img[:, token_start:, :])
            if self.prior_feedback_detach_img:
                img_feedback_context = img_feedback_context.detach()

        def encode_prior_features(
            tokens,
            blocks,
            feedback_layers=None,
            prefuse_layers=None,
            feedback_name=None,
            feedback_present=None,
        ):
            for layer_idx, block in enumerate(blocks):
                if self.prior_feedback_mode == "encoder_xs":
                    img_feedback = feedback_layers[layer_idx](img_feedback_context)
                    if collect_diagnostics:
                        if not hasattr(self, "prior_feedback_values"):
                            self.prior_feedback_values = []
                        feedback_entry = {
                            feedback_name: img_feedback.detach().float().norm(dim=-1).mean(dim=-1)
                        }
                        if feedback_present is not None:
                            feedback_entry[f"{feedback_name}_present"] = feedback_present.detach().view(-1)
                        self.prior_feedback_values.append(feedback_entry)
                    tokens = prefuse_layers[layer_idx](torch.cat([tokens, img_feedback], dim=-1))
                tokens = block(tokens, pos_img_original)
            return tokens

        def replace_image_tokens(f_img, image_tokens):
            if token_start == 0:
                return image_tokens
            return torch.cat([f_img[:, :token_start, :], image_tokens], dim=1)

        def feedback_prior_layer(
            tokens,
            prior_idx,
            f_img,
            blocks,
            feedback_layers,
            prefuse_layers,
            feedback_name,
            feedback_present,
        ):
            img_context = self.prior_feedback_norm(f_img[:, token_start:, :])
            if self.prior_feedback_detach_img:
                img_context = img_context.detach()
            img_feedback = feedback_layers[prior_idx](img_context)
            if collect_diagnostics:
                if not hasattr(self, "prior_feedback_values"):
                    self.prior_feedback_values = []
                feedback_entry = {
                    feedback_name: img_feedback.detach().float().norm(dim=-1).mean(dim=-1)
                }
                if feedback_present is not None:
                    feedback_entry[f"{feedback_name}_present"] = feedback_present.detach().view(-1)
                self.prior_feedback_values.append(feedback_entry)
            tokens = prefuse_layers[prior_idx](torch.cat([tokens, img_feedback], dim=-1))
            return blocks[prior_idx](tokens, pos_img_original)

        # Prior encoders run once per view. Fusion slots below reuse these final
        # prior features through separate zero-initialized adapters.
        if self.prior_feedback_mode == "interleaved_xs":
            feat_depth_encoded = feat_depth
            feat_intr_encoded = feat_intr
        else:
            feat_depth_encoded = (
                encode_prior_features(
                    feat_depth,
                    self.dec_blocks_depth,
                    self.img_to_depth_feedback,
                    self.depth_xs_prefuse,
                    "depth",
                    depth_present,
                )
                if depth_any
                else None
            )
            feat_intr_encoded = (
                encode_prior_features(
                    feat_intr,
                    self.dec_blocks_ray_dir,
                    self.img_to_intrinsics_feedback,
                    self.intrinsics_xs_prefuse,
                    "intrinsics",
                    intrinsics_present,
                )
                if intrinsics_any
                else None
            )
        feat_rotation_encoded = None
        feat_translation_encoded = None
        if self.use_pose_additive and pose_any:
            if self.prior_feedback_mode == "interleaved_xs":
                feat_rotation_encoded = feat_rotation
                feat_translation_encoded = feat_translation
            else:
                feat_rotation_encoded = encode_prior_features(
                    feat_rotation,
                    self.dec_blocks_rotation,
                    self.img_to_rotation_feedback,
                    self.rotation_xs_prefuse,
                    "rotation",
                    pose_present,
                )
                feat_translation_encoded = encode_prior_features(
                    feat_translation,
                    self.dec_blocks_translation,
                    self.img_to_translation_feedback,
                    self.translation_xs_prefuse,
                    "translation",
                    pose_present,
                )
        plucker_feat_encoded = None
        if self.use_plucker_additive and complete_geometry_any:
            if self.prior_feedback_mode == "interleaved_xs":
                plucker_feat_encoded = plucker_feat
            else:
                plucker_feat_encoded = encode_prior_features(
                    plucker_feat,
                    self.dec_blocks_plucker,
                    self.img_to_plucker_feedback,
                    self.plucker_xs_prefuse,
                    "plucker",
                    pose_present & intrinsics_present,
                )

        def apply_prior_layer(prior_idx, f_img):
            nonlocal feat_depth_encoded, feat_intr_encoded, feat_rotation_encoded
            nonlocal feat_translation_encoded, plucker_feat_encoded
            if prior_idx >= self.prior_fusion_layers:
                return f_img

            if self.prior_feedback_mode == "interleaved_xs":
                if depth_any:
                    feat_depth_encoded = feedback_prior_layer(
                        feat_depth_encoded,
                        prior_idx,
                        f_img,
                        self.dec_blocks_depth,
                        self.img_to_depth_feedback,
                        self.depth_xs_prefuse,
                        "depth",
                        depth_present,
                    )
                if intrinsics_any:
                    feat_intr_encoded = feedback_prior_layer(
                        feat_intr_encoded,
                        prior_idx,
                        f_img,
                        self.dec_blocks_ray_dir,
                        self.img_to_intrinsics_feedback,
                        self.intrinsics_xs_prefuse,
                        "intrinsics",
                        intrinsics_present,
                    )
                if self.use_pose_additive and pose_any:
                    feat_rotation_encoded = feedback_prior_layer(
                        feat_rotation_encoded,
                        prior_idx,
                        f_img,
                        self.dec_blocks_rotation,
                        self.img_to_rotation_feedback,
                        self.rotation_xs_prefuse,
                        "rotation",
                        pose_present,
                    )
                    feat_translation_encoded = feedback_prior_layer(
                        feat_translation_encoded,
                        prior_idx,
                        f_img,
                        self.dec_blocks_translation,
                        self.img_to_translation_feedback,
                        self.translation_xs_prefuse,
                        "translation",
                        pose_present,
                    )
                if self.use_plucker_additive and complete_geometry_any:
                    plucker_feat_encoded = feedback_prior_layer(
                        plucker_feat_encoded,
                        prior_idx,
                        f_img,
                        self.dec_blocks_plucker,
                        self.img_to_plucker_feedback,
                        self.plucker_xs_prefuse,
                        "plucker",
                        pose_present & intrinsics_present,
                    )

            # Missing priors are replaced before adaptation, so the decoder
            # can distinguish "known absent" from a zero-valued prior.
            prior_device = f_img.device
            depth_mask = depth_present.to(prior_device).view(-1, 1, 1)
            intr_mask = intrinsics_present.to(prior_device).view(-1, 1, 1)
            pose_mask = pose_present.to(prior_device).view(-1, 1, 1)
            depth_cross_residual = None

            if depth_any:
                depth_f = torch.where(
                    depth_mask,
                    feat_depth_encoded,
                    self.masked_depth_prior_token,
                )
                depth_scale_f = torch.where(
                    depth_mask,
                    depth_scale_feat,
                    self.masked_depth_scale_prior_token,
                )
            else:
                depth_f = self.masked_depth_prior_token
                depth_scale_f = self.masked_depth_scale_prior_token
            if intrinsics_any:
                intr_f = torch.where(
                    intr_mask,
                    feat_intr_encoded,
                    self.masked_intrinsics_prior_token,
                )
            else:
                intr_f = self.masked_intrinsics_prior_token
            depth_f = self.depth_prior_up(depth_f)
            intr_f = self.intrinsics_prior_up(intr_f)

            # Adapters start as exact zeros, making the pretrained decoder
            # behavior unchanged until training learns to use each prior.
            if self.prior_fusion_mode == "additive_plucker_only":
                intrinsics_adapted = torch.zeros_like(depth_f)
            else:
                intrinsics_adapted = self.intrinsics_adapters[prior_idx](intr_f)
            if self.use_pose_additive:
                if pose_any:
                    rot_f = torch.where(
                        pose_mask,
                        feat_rotation_encoded,
                        self.masked_rotation_prior_token,
                    )
                    trans_f = torch.where(
                        pose_mask,
                        feat_translation_encoded,
                        self.masked_translation_prior_token,
                    )
                else:
                    rot_f = self.masked_rotation_prior_token
                    trans_f = self.masked_translation_prior_token
                rot_f = self.rotation_prior_up(rot_f)
                trans_f = self.translation_prior_up(trans_f)
                rotation_adapted = self.rotation_adapters[prior_idx](rot_f)
                translation_adapted = self.translation_adapters[prior_idx](trans_f)
            else:
                rotation_adapted = torch.zeros_like(intrinsics_adapted)
                translation_adapted = torch.zeros_like(intrinsics_adapted)
            
            depth_adapted = self.depth_adapters[prior_idx](depth_f)
            
            depth_scale_f = self.depth_scale_prior_up(depth_scale_f)
            depth_scale_adapted = self.depth_scale_adapters[prior_idx](depth_scale_f)
            plucker_adapted = None
            pose_scale_adapted = None
            complete_geometry_mask = None
            if self.use_plucker_additive and complete_geometry_any:
                complete_geometry_mask = (pose_present & intrinsics_present).to(depth_f.device).view(-1, 1, 1)
                plucker_f = plucker_feat_encoded
                plucker_f = self.plucker_prior_up(plucker_f)
                plucker_adapted = self.plucker_adapters[prior_idx](plucker_f)
                pose_scale_f = pose_scale_global_feat.expand(-1, n_image_tokens, -1)
                pose_scale_f = self.pose_scale_prior_up(pose_scale_f)
                pose_scale_adapted = self.pose_scale_adapters[prior_idx](pose_scale_f)
                plucker_adapted = plucker_adapted * complete_geometry_mask.to(plucker_adapted.dtype)
                pose_scale_adapted = pose_scale_adapted * complete_geometry_mask.to(pose_scale_adapted.dtype)
            elif self.use_plucker_additive:
                complete_geometry_mask = (pose_present & intrinsics_present).to(depth_f.device).view(-1, 1, 1)
                plucker_adapted = torch.zeros_like(depth_adapted)
                pose_scale_adapted = torch.zeros_like(depth_adapted)

            if collect_diagnostics:
                if not hasattr(self, "adapter_values"):
                    self.adapter_values = []
                # These detached norms are used only for logging prior
                # contribution magnitudes; they do not affect gradients.
                adapter_entry = {
                    "rotation": rotation_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                    "translation": translation_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                    "intrinsics": intrinsics_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                    "depth": depth_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                    "depth_scale": depth_scale_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                }
                if self.use_plucker_additive:
                    adapter_entry.update({
                        "plucker": plucker_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                        "pose_scale": pose_scale_adapted.detach().float().norm(dim=-1).mean(dim=-1),
                        "plucker_present": complete_geometry_mask.detach().view(-1),
                        "pose_scale_present": complete_geometry_mask.detach().view(-1),
                    })
                    if plucker_stats is not None:
                        adapter_entry.update(plucker_stats)
                        if not hasattr(self, "plucker_prior_values"):
                            self.plucker_prior_values = []
                        self.plucker_prior_values.append(plucker_stats)
                self.adapter_values.append(adapter_entry)

            prior_update = (
                rotation_adapted
                + translation_adapted
                + intrinsics_adapted
                + depth_adapted
                + depth_scale_adapted
            )
            if self.use_plucker_additive:
                prior_update = prior_update + plucker_adapted + pose_scale_adapted
            
            image_tokens = f_img[:, token_start:, :] + prior_update
            return replace_image_tokens(f_img, image_tokens)

        prior_layer_offset = 0


        final_output.append((f_state, f_img))
        for i in range(len(self.dec_blocks)):
            blk_state = self.dec_blocks_state[i]
            blk_img = self.dec_blocks[i]

            # State and image streams cross-attend to each other, matching the
            # recurrent CUT3R decoder pattern.
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                if return_state_cross_attn:
                    f_state, _, cross_attn_logits = checkpoint(
                        blk_state,
                        *final_output[-1][::+1],
                        pos_state,
                        pos_img,
                        True,
                        use_reentrant=not self.fixed_input_length,
                    )
                    state_cross_attn_logits.append(cross_attn_logits)
                else:
                    f_state, _ = checkpoint(blk_state, *final_output[-1][::+1], pos_state, pos_img, use_reentrant=not self.fixed_input_length)
 
                f_img, _ = checkpoint(blk_img, *final_output[-1][::-1], pos_img, pos_state, use_reentrant=not self.fixed_input_length)
            else:

                # final_output[-1]: (f_state, f_img)
                if return_state_cross_attn:
                    f_state, _, cross_attn_logits = blk_state(
                        *final_output[-1][::+1], pos_state, pos_img, return_attn=True
                    )
                    state_cross_attn_logits.append(cross_attn_logits)
                else:
                    f_state, _ = blk_state(*final_output[-1][::+1], pos_state, pos_img)
                

                f_img, _ = blk_img(*final_output[-1][::-1], pos_img, pos_state)


            f_img = apply_prior_layer(i + prior_layer_offset, f_img)


            final_output.append((f_state, f_img))
            
        # Drop the duplicate pre-decoder feature snapshot and normalize the
        # last state/image streams before returning all decoder snapshots.
        del final_output[1]
        final_output[-1] = (self.dec_norm_state(final_output[-1][0]), self.dec_norm(final_output[-1][1]))
        return zip(*final_output), current_fimg_tokens, state_cross_attn_logits

    def _downstream_head(self, decout, img_shape, **kwargs):
        # Wrap the selected CUT3R head so the rest of the training/eval code can
        # call Blind3r like other architectures.
        head = getattr(self, f"head")
        return head(decout, img_shape, **kwargs)

    def _init_state(self, image_tokens, image_pos):
        # Project learned register tokens into decoder dimension once at the
        # start of a sequence.
        state_feat, state_pos, _ = self._encode_state(image_tokens, image_pos)
        state_feat = self.decoder_embed_state(state_feat)
        return state_feat, state_pos

    def _recurrent_rollout(self, state_feat, state_pos, current_feat, current_pos, pose_feat, pose_pos, init_state_feat, **kwargs):
        # Thin wrapper around _decoder that returns the final updated state plus
        # all decoder features needed by the prediction head.
        
        # inside _decoder: final_output.append((f_state, f_img))
        
        
        # new_state_feat[-1].shape: torch.Size([8, 768, 768])
        # dec[-1].shape: torch.Size([8, 197, 768])
        (
            (new_state_feat, dec),
            current_fimg_tokens,
            state_cross_attn_logits,
        ) = self._decoder(
            state_feat, state_pos, current_feat, current_pos, pose_feat, pose_pos, **kwargs
        )

        new_state_feat = new_state_feat[-1]
        return new_state_feat, dec, current_fimg_tokens, state_cross_attn_logits

    def _ttt3r_state_update_mask(self, update_mask, state_cross_attn_logits, view_idx):
        if self.model_update_type == "cut3r" or view_idx == 0:
            return update_mask, None
        if self.model_update_type != "ttt3r":
            raise ValueError(f"unsupported model_update_type={self.model_update_type!r}")
        if not state_cross_attn_logits:
            raise RuntimeError("TTT3R update requested, but no state cross-attention logits were collected")

        attn_logits = torch.stack(
            [logits.to(device=update_mask.device, dtype=torch.float32) for logits in state_cross_attn_logits],
            dim=0,
        )
        beta = torch.sigmoid(attn_logits.mean(dim=(0, 2, 4))).to(dtype=update_mask.dtype)
        return update_mask * beta[..., None], beta

    def _return_state_cross_attn(self, view_idx):
        return (
            self.model_update_type in (
                "state_afg_img_ttt3r",
                "state_afg_pose_ttt3r",
                "ttt3r",
            )
            and view_idx > 0
        )

    def _state_cross_attn_beta(self, state_cross_attn_logits, device, dtype):
        if not state_cross_attn_logits:
            raise RuntimeError(
                f"{self.model_update_type} update requested, but no state cross-attention logits were collected"
            )

        attn_logits = torch.stack(
            [logits.to(device=device, dtype=torch.float32) for logits in state_cross_attn_logits],
            dim=0,
        )
        return torch.sigmoid(attn_logits.mean(dim=(0, 2, 4))).to(dtype=dtype)

    def _state_afg_pose_ttt3r_update_mask(
        self,
        update_mask,
        state_cross_attn_logits,
        afg_pose_feat,
        prev_afg_pose_feat,
    ):
        device = update_mask.device
        dtype = update_mask.dtype
        ttt3r_beta = self._state_cross_attn_beta(
            state_cross_attn_logits,
            device=device,
            dtype=dtype,
        )
        if afg_pose_feat is None or prev_afg_pose_feat is None:
            raise RuntimeError("AFG-Pose update requested, but current or previous pose feature is missing")

        afg_pose_feat = afg_pose_feat.squeeze(1).to(device=device, dtype=torch.float32)
        prev_afg_pose_feat = prev_afg_pose_feat.squeeze(1).to(device=device, dtype=torch.float32)
        afg_pose_distance = torch.linalg.vector_norm(afg_pose_feat - prev_afg_pose_feat, dim=-1)
        afg_pose_alpha = torch.sigmoid(afg_pose_distance - self.afg_pose_tau).to(dtype=dtype)

        afg_alpha_beta = afg_pose_alpha[:, None] * ttt3r_beta
        state_update_mask = update_mask * afg_alpha_beta[..., None]

        diagnostics = {
            "afg_alpha": afg_pose_alpha.detach(),
            "afg_distance": afg_pose_distance.detach(),
            "afg_effective_update": state_update_mask.detach(),
        }
        return state_update_mask, diagnostics

    def _state_afg_img_ttt3r_update_mask(
        self,
        update_mask,
        state_cross_attn_logits,
        afg_img_feat,
        prev_afg_img_feat,
    ):
        device = update_mask.device
        dtype = update_mask.dtype
        ttt3r_beta = self._state_cross_attn_beta(
            state_cross_attn_logits,
            device=device,
            dtype=dtype,
        )
        if afg_img_feat is None or prev_afg_img_feat is None:
            raise RuntimeError("AFG-Img update requested, but current or previous image feature is missing")

        afg_img_feat = afg_img_feat.squeeze(1).to(device=device, dtype=torch.float32)
        prev_afg_img_feat = prev_afg_img_feat.squeeze(1).to(device=device, dtype=torch.float32)
        afg_distance = torch.linalg.vector_norm(afg_img_feat - prev_afg_img_feat, dim=-1)
        afg_alpha = torch.sigmoid(afg_distance - self.afg_tau).to(dtype=dtype)

        afg_alpha_beta = afg_alpha[:, None] * ttt3r_beta
        state_update_mask = update_mask * afg_alpha_beta[..., None]

        diagnostics = {
            "afg_alpha": afg_alpha.detach(),
            "afg_distance": afg_distance.detach(),
            "afg_effective_update": state_update_mask.detach(),
        }
        return state_update_mask, diagnostics

    def _state_update_mask(
        self,
        update_mask,
        state_cross_attn_logits,
        view_idx,
        afg_img_feat=None,
        prev_afg_img_feat=None,
        afg_pose_feat=None,
        prev_afg_pose_feat=None,
    ):
        if self.model_update_type == "state_afg_img_ttt3r":
            if view_idx == 0:
                return update_mask, None, None
            state_update_mask, diagnostics = self._state_afg_img_ttt3r_update_mask(
                update_mask,
                state_cross_attn_logits,
                afg_img_feat,
                prev_afg_img_feat,
            )
            return state_update_mask, None, diagnostics
        if self.model_update_type == "state_afg_pose_ttt3r":
            if view_idx == 0:
                return update_mask, None, None
            state_update_mask, diagnostics = self._state_afg_pose_ttt3r_update_mask(
                update_mask,
                state_cross_attn_logits,
                afg_pose_feat,
                prev_afg_pose_feat,
            )
            return state_update_mask, None, diagnostics

        state_update_mask, state_update_beta = self._ttt3r_state_update_mask(
            update_mask,
            state_cross_attn_logits,
            view_idx,
        )
        return state_update_mask, state_update_beta, None

    def _get_img_level_feat(self, feat):
        # LocalMemory operates on one global token per view; average-pooling is
        # the same compact summary used by related CUT3R variants.
        return torch.mean(feat, dim=1, keepdim=True)

    def _forward_encoder(self, views):
        ray_dirs = self._ray_dirs_for_views(views)
        shape, feat_ls, pos = self._encode_views(views, ray_dirs=ray_dirs)
        feat = feat_ls[-1]

        # Per-forward metric buffers consumed by loss_of_one_batch logging.
        self.adapter_values = []
        self.prior_feedback_values = []
        self.plucker_prior_values = []
        self.pose_adaln_values = []
        self.update_values = []
        self.ttt3r_update_values = []

        self._tbptt_afg_prev_img_feat = None
        self._tbptt_afg_prev_pose_feat = None

        state_feat, state_pos = self._init_state(feat[0], pos[0])
        mem = self.pose_retriever.mem.expand(feat[0].shape[0], -1, -1)
        init_state_feat = state_feat.clone()
        init_mem = mem.clone()
        return (feat, pos, shape), (
            init_state_feat,
            init_mem,
            state_feat,
            state_pos,
            mem,
        )

    def _forward_decoder_step(
        self,
        views,
        i,
        feat_i,
        pos_i,
        shape_i,
        init_state_feat,
        init_mem,
        state_feat,
        state_pos,
        mem,
    ):

        needs_global_img_feat = self.pose_head_flag or self.model_update_type in (
            "state_afg_img_ttt3r",
            "state_afg_pose_ttt3r",
        )
        global_img_feat_i = self._get_img_level_feat(feat_i) if needs_global_img_feat else None
        if self.pose_head_flag:
            if i == 0:
                pose_feat_i = self.pose_token.expand(feat_i.shape[0], -1, -1)
            else:
                pose_feat_i = self.pose_retriever.inquire(global_img_feat_i, mem)
            pose_pos_i = -torch.ones(feat_i.shape[0], 1, 2, device=feat_i.device, dtype=pos_i.dtype)
        else:
            pose_feat_i = None
            pose_pos_i = None

        masks = self._compute_read_write_masks(views[i])

        # unproject pixels: K^{-1} [u,v,1]
        ray_dirs_noised = get_ray_dirs(views[i]["camera_intrinsics_noised"], views[i]["img"].shape[2], views[i]["img"].shape[3])
        (
            new_state_feat,
            dec,
            current_fimg_tokens,
            state_cross_attn_logits,
        ) = self._recurrent_rollout(
            state_feat, state_pos, feat_i, pos_i, pose_feat_i, pose_pos_i, init_state_feat,
            img_mask=views[i]["img_mask"], reset_mask=views[i]["reset"], update=views[i].get("update", None),
            pose_present=views[i]["pose_present"], intrinsics_present=views[i]["intrinsics_present"],
            depth_present=views[i]["depth_present"], camera_pose=views[i]["camera_pose_noised"],
            ray_dir=ray_dirs_noised, depth=views[i]["depthmap_noised"], extra_true_shape=views[i]["true_shape"],
            translation_scale_known=views[i]["is_metric"], 
            prior_presence=views[i].get("_blind3r_prior_presence"),
            read_mask_bool=masks["read_mask_bool"],
            return_state_cross_attn=self._return_state_cross_attn(i),
        )

        if self.pose_head_flag:
            out_pose_feat_i = dec[-1][:, 0:1]
            new_mem = self.pose_retriever.update_mem(mem, global_img_feat_i, out_pose_feat_i)
        else:
            new_mem = mem
        
        head_input = [dec[0].float(), dec[self.dec_depth * 2 // 4][:, 1:].float(), dec[self.dec_depth * 3 // 4][:, 1:].float(), dec[self.dec_depth].float()]
        res = self._downstream_head(head_input, shape_i, pos=pos_i)
        
        write_mask_bool = masks["write_mask_bool"]
        update_mask = write_mask_bool[:, None, None].float()
        state_update_mask, state_update_beta, state_aux_entry = self._state_update_mask(
            update_mask,
            state_cross_attn_logits,
            i,
            afg_img_feat=global_img_feat_i,
            prev_afg_img_feat=getattr(self, "_tbptt_afg_prev_img_feat", None),
            afg_pose_feat=out_pose_feat_i if self.pose_head_flag else None,
            prev_afg_pose_feat=getattr(self, "_tbptt_afg_prev_pose_feat", None),
        )

        if self._collect_inference_diagnostics():
            update_entry = {
                "img_present": masks["img_present"].detach(),
                "pose_present": masks["pose_present"].detach(),
                "intrinsics_present": masks["intrinsics_present"].detach(),
                "depth_present": masks["depth_present"].detach(),
                "prior_present": masks["prior_present"].detach(),
                "usable_input": masks["usable_input"].detach(),
                "can_read": masks["can_read"].detach(),
                "can_write": masks["can_write"].detach(),
                "update_requested": masks["update_requested"].detach(),
                "did_read": masks["read_mask_bool"].detach(),
                "did_update": write_mask_bool.detach(),
            }
            if state_update_beta is not None:
                update_entry["ttt3r_beta"] = state_update_beta.detach()
                self.ttt3r_update_values.append(state_update_beta.detach())
            if state_aux_entry is not None:
                update_entry.update(state_aux_entry)
            self.update_values.append(update_entry)

        # Only dense evidence updates recurrent state / pose memory.
        # pose/K-only frames can still produce predictions, but do not write state.
        state_feat = new_state_feat * state_update_mask + state_feat * (1 - state_update_mask)
        mem = new_mem * update_mask + mem * (1 - update_mask)

        raw_reset_mask = views[i]["reset"]
        if raw_reset_mask is not None:
            reset_mask = raw_reset_mask[:, None, None].float()
            state_feat = init_state_feat * reset_mask + state_feat * (1 - reset_mask)
            mem = init_mem * reset_mask + mem * (1 - reset_mask)
        if self.model_update_type in ("state_afg_img_ttt3r", "state_afg_pose_ttt3r"):
            self._tbptt_afg_prev_img_feat = global_img_feat_i.detach()
            if self.pose_head_flag:
                self._tbptt_afg_prev_pose_feat = out_pose_feat_i.detach()

        return res, (state_feat, mem)

    def _forward_impl(self, views, ret_state=False):


        # Full sequence forward:
        # 1. encode available RGB for all views,
        # 2. initialize recurrent state from view 0 token geometry,
        # 3. roll through views, injecting geometry priors in the decoder,
        # 4. read cache from any available signal and write state/memory only
        #    from dense evidence.
        with self._phase("state_and_ray_bookkeeping"):
            ray_dirs = self._ray_dirs_for_views(views)
        with self._phase("encoder"):
            shape, feat_ls, pos = self._encode_views(views, ray_dirs=ray_dirs)
        feat = feat_ls[-1]
        # Per-forward metric buffers consumed by loss_of_one_batch logging.
        self.adapter_values = []
        self.prior_feedback_values = []
        self.plucker_prior_values = []
        self.pose_adaln_values = []
        self.update_values = []
        self.ttt3r_update_values = []

        state_feat, state_pos = self._init_state(feat[0], pos[0])
        mem = self.pose_retriever.mem.expand(feat[0].shape[0], -1, -1)
        init_state_feat = state_feat.clone()
        init_mem = mem.clone()
        
        all_state_args = [(state_feat, state_pos, init_state_feat, mem, init_mem)]
        ress = []
        afg_prev_img_feat = None
        afg_prev_pose_feat = None

        for i in range(len(views)):
            with self._phase("state_and_ray_bookkeeping"):
                feat_i = feat[i]
                pos_i = pos[i]
                needs_global_img_feat = self.pose_head_flag or self.model_update_type in (
                    "state_afg_img_ttt3r",
                    "state_afg_pose_ttt3r",
                )
                global_img_feat_i = self._get_img_level_feat(feat_i) if needs_global_img_feat else None
                if self.pose_head_flag:
                    if i == 0:
                        # First view has no previous memory to query.
                        pose_feat_i = self.pose_token.expand(feat_i.shape[0], -1, -1)
                    else:
                        pose_feat_i = self.pose_retriever.inquire(global_img_feat_i, mem)
                    pose_pos_i = -torch.ones(feat_i.shape[0], 1, 2, device=feat_i.device, dtype=pos_i.dtype)
                else:
                    pose_feat_i = None
                    pose_pos_i = None

                masks = self._compute_read_write_masks(views[i])
                ray_dirs_noised = ray_dirs[i]

            with self._phase("recurrent_decoder_and_priors"):
                (
                    new_state_feat,
                    dec,
                    current_fimg_tokens,
                    state_cross_attn_logits,
                ) = self._recurrent_rollout(
                    state_feat, state_pos, feat_i, pos_i, pose_feat_i, pose_pos_i, init_state_feat,
                    img_mask=views[i]["img_mask"], reset_mask=views[i]["reset"], update=views[i].get("update", None),
                    pose_present=views[i]["pose_present"], intrinsics_present=views[i]["intrinsics_present"],
                    depth_present=views[i]["depth_present"], camera_pose=views[i]["camera_pose_noised"],
                    ray_dir=ray_dirs_noised, depth=views[i]["depthmap_noised"], extra_true_shape=views[i]["true_shape"],
                    translation_scale_known=views[i]["is_metric"],
                    prior_presence=views[i].get("_blind3r_prior_presence"),
                    # fimg_cache=fimg_cache,
                    read_mask_bool=masks["read_mask_bool"],
                    return_state_cross_attn=self._return_state_cross_attn(i),
                )
            with self._phase("state_and_ray_bookkeeping"):
                out_pose_feat_i = dec[-1][:, 0:1]
                new_mem = self.pose_retriever.update_mem(mem, global_img_feat_i, out_pose_feat_i)

            # if self.fimg_fusion_mode == "final":
            #     # local f_img window attention.
            #     # dec: updated tokens(with pose token)
            #     # current_fimg_tokens: non-updated tokens(without pose tokens)
            #     dec, current_fimg_tokens = self._apply_fimg_window(
            #         dec,
            #         fimg_cache,
            #         read_mask_bool=masks["read_mask_bool"],
            #     )

            # The linear pose head expects a few decoder-depth snapshots, not
            # just the final layer.
            if current_fimg_tokens is None:
                current_fimg_tokens, _ = self._get_image_tokens_from_final_dec(dec)
            
            with self._phase("prediction_head"):
                head_input = [dec[0].float(), dec[self.dec_depth * 2 // 4][:, 1:].float(), dec[self.dec_depth * 3 // 4][:, 1:].float(), dec[self.dec_depth].float()]
                res = self._downstream_head(head_input, shape[i], pos=pos_i)
            
            # res = self._attach_ray_dir_prediction(res, current_fimg_tokens, shape[i])
            
            ress.append(res)

            with self._phase("state_and_ray_bookkeeping"):
                write_mask_bool = masks["write_mask_bool"]
                update_mask = write_mask_bool[:, None, None].float()
                state_update_mask, state_update_beta, state_aux_entry = self._state_update_mask(
                    update_mask,
                    state_cross_attn_logits,
                    i,
                    afg_img_feat=global_img_feat_i,
                    prev_afg_img_feat=afg_prev_img_feat,
                    afg_pose_feat=out_pose_feat_i if self.pose_head_flag else None,
                    prev_afg_pose_feat=afg_prev_pose_feat,
                )

            if self._collect_inference_diagnostics():
                update_entry = {
                    "img_present": masks["img_present"].detach(),
                    "pose_present": masks["pose_present"].detach(),
                    "intrinsics_present": masks["intrinsics_present"].detach(),
                    "depth_present": masks["depth_present"].detach(),
                    "prior_present": masks["prior_present"].detach(),
                    "usable_input": masks["usable_input"].detach(),
                    "can_read": masks["can_read"].detach(),
                    "can_write": masks["can_write"].detach(),
                    "update_requested": masks["update_requested"].detach(),
                    "did_read": masks["read_mask_bool"].detach(),
                    "did_update": write_mask_bool.detach(),
                }
                if state_update_beta is not None:
                    update_entry["ttt3r_beta"] = state_update_beta.detach()
                    self.ttt3r_update_values.append(state_update_beta.detach())
                if state_aux_entry is not None:
                    update_entry.update(state_aux_entry)
                self.update_values.append(update_entry)

            # Only dense evidence updates recurrent state / pose memory.
            # pose/K-only frames can still produce predictions, but do not write state.
            with self._phase("state_and_ray_bookkeeping"):
                state_feat = new_state_feat * state_update_mask + state_feat * (1 - state_update_mask)
                mem = new_mem * update_mask + mem * (1 - update_mask)

                raw_reset_mask = views[i]["reset"]

                if raw_reset_mask is not None:
                    reset_mask = raw_reset_mask[:, None, None].float()
                    state_feat = init_state_feat * reset_mask + state_feat * (1 - reset_mask)
                    mem = init_mem * reset_mask + mem * (1 - reset_mask)
                if self.model_update_type in ("state_afg_img_ttt3r", "state_afg_pose_ttt3r"):
                    afg_prev_img_feat = global_img_feat_i.detach()
                    if self.pose_head_flag:
                        afg_prev_pose_feat = out_pose_feat_i.detach()

            all_state_args.append((state_feat, state_pos, init_state_feat, mem, init_mem))
            
        if ret_state:
            return ress, views, all_state_args
        return ress, views

    def forward_recurrent(self, views, device=None, ret_state=False):
        """Run inference while encoding and decoding one view at a time."""
        if not views:
            raise ValueError("forward_recurrent requires at least one view")

        # Keep the same per-sequence diagnostics contract as the regular
        # full-sequence forward. The AFG history is stored on the model by
        # _forward_decoder_step, so it must not leak across benchmark samples.
        self.adapter_values = []
        self.prior_feedback_values = []
        self.plucker_prior_values = []
        self.pose_adaln_values = []
        self.update_values = []
        self.ttt3r_update_values = []

        self._tbptt_afg_prev_img_feat = None
        self._tbptt_afg_prev_pose_feat = None

        ress = []
        all_state_args = [] if ret_state else None
        for i, view in enumerate(views):
            # _encode_views retains Blind3r's RGB/depth/masked-token selection,
            # but receives only the current view so encoder features from the
            # complete sequence are never materialized together.
            with self._phase("state_and_ray_bookkeeping"):
                ray_dirs = self._ray_dirs_for_views([view])
                img_mask = view["img_mask"].unsqueeze(0).clone()
                if i > 0:
                    if getattr(self, "raymap_only", False):
                        img_mask.fill_(False)
                    elif getattr(self, "rgb_only", False):
                        img_mask.fill_(True)
            with self._phase("encoder"):
                shape, feat_ls, pos = self._encode_views(
                    [view], img_mask=img_mask, ray_dirs=ray_dirs
                )
                feat_i = feat_ls[-1][0]
                pos_i = pos[0]
                shape_i = shape[0]

            if i == 0:
                with self._phase("state_and_ray_bookkeeping"):
                    state_feat, state_pos = self._init_state(feat_i, pos_i)
                    mem = self.pose_retriever.mem.expand(
                        feat_i.shape[0], -1, -1
                    )
                    init_state_feat = state_feat.clone()
                    init_mem = mem.clone()
                    if ret_state:
                        all_state_args.append(
                            (
                                state_feat,
                                state_pos,
                                init_state_feat,
                                mem,
                                init_mem,
                            )
                        )

            res, (state_feat, mem) = self._forward_decoder_step(
                views,
                i,
                feat_i=feat_i,
                pos_i=pos_i,
                shape_i=shape_i,
                init_state_feat=init_state_feat,
                init_mem=init_mem,
                state_feat=state_feat,
                state_pos=state_pos,
                mem=mem,
            )
            ress.append(res)
            if ret_state:
                all_state_args.append(
                    (state_feat, state_pos, init_state_feat, mem, init_mem)
                )

            # Drop the current encoder containers before materializing features
            # for the next view. Predictions, diagnostics, and recurrent state
            # retain their existing sequence-level behavior.
            del shape, feat_ls, pos, feat_i, pos_i, shape_i, ray_dirs, img_mask

        if ret_state:
            return ress, views, all_state_args
        return ress, views

    def forward(self, views, ret_state=False):
        # Match the ARCroco3DStereoOutput interface used by loss/inference code.
        if ret_state:
            ress, views, state_args = self._forward_impl(views, ret_state=ret_state)
            return ARCroco3DStereoOutput(ress=ress, views=views), state_args
        else:
            ress, views = self._forward_impl(views, ret_state=ret_state)
            return ARCroco3DStereoOutput(ress=ress, views=views)
