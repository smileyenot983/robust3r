# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# modified from DUSt3R

import torch
import torch.nn as nn

from itertools import repeat
import collections.abc
from torch.nn.functional import scaled_dot_product_attention
from functools import partial


def _ntuple(n):
    def parse(x):
        if isinstance(x, collections.abc.Iterable) and not isinstance(x, str):
            return x
        return tuple(repeat(x, n))

    return parse


to_2tuple = _ntuple(2)


def drop_path(
    x, drop_prob: float = 0.0, training: bool = False, scale_by_keep: bool = True
):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (
        x.ndim - 1
    )  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
    if keep_prob > 0.0 and scale_by_keep:
        random_tensor.div_(keep_prob)
    return x * random_tensor


class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks)."""

    def __init__(self, drop_prob: float = 0.0, scale_by_keep: bool = True):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob
        self.scale_by_keep = scale_by_keep

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training, self.scale_by_keep)

    def extra_repr(self):
        return f"drop_prob={round(self.drop_prob,3):0.3f}"


class Mlp(nn.Module):
    """MLP as used in Vision Transformer, MLP-Mixer and related networks"""

    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        act_layer=nn.GELU,
        bias=True,
        drop=0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        bias = to_2tuple(bias)
        drop_probs = to_2tuple(drop)

        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias[0])
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop_probs[0])
        self.fc2 = nn.Linear(hidden_features, out_features, bias=bias[1])
        self.drop2 = nn.Dropout(drop_probs[1])

    def forward(self, x):
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class Attention(nn.Module):

    def __init__(
        self, dim, rope=None, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.rope = rope.float() if rope is not None else None

    def forward(self, x, xpos):
        B, N, C = x.shape

        qkv = (
            self.qkv(x)
            .reshape(B, N, 3, self.num_heads, C // self.num_heads)
            .transpose(1, 3)
        )
        q, k, v = [qkv[:, :, i] for i in range(3)]

        q_type = q.dtype
        k_type = k.dtype
        if self.rope is not None:
            q = q.float()
            k = k.float()
            with torch.autocast(device_type="cuda", enabled=False):
                q = self.rope(q, xpos)
                k = self.rope(k, xpos)
            q = q.to(q_type)
            k = k.to(k_type)

        x = (
            scaled_dot_product_attention(
                query=q, key=k, value=v, dropout_p=self.attn_drop.p, scale=self.scale
            )
            .transpose(1, 2)
            .reshape(B, N, C)
        )

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        rope=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            rope=rope,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, xpos):
        x = x + self.drop_path(self.attn(self.norm1(x), xpos))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
    

class ConditionedEncoderBlock(nn.Module):

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        rope=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            rope=rope,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

        self.mlp_depth = Mlp(
            in_features=dim
        )

        self.mlp_intr = Mlp(
            in_features=dim
        )

    def forward(self, x, depth, intr, xpos):
        x = x + self.drop_path(self.attn(self.norm1(x), xpos))

        if intr is not None:
            
            x = x + self.mlp_intr(intr)
        if depth is not None:
            x = x + self.mlp_depth(depth)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class CrossAttention(nn.Module):

    def __init__(
        self, dim, rope=None, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0
    ):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        self.scale = head_dim**-0.5

        self.projq = nn.Linear(dim, dim, bias=qkv_bias)
        self.projk = nn.Linear(dim, dim, bias=qkv_bias)
        self.projv = nn.Linear(dim, dim, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.rope = rope.float() if rope is not None else None

    def forward(self, query, key, value, qpos, kpos, return_attn=False):
        B, Nq, C = query.shape
        Nk = key.shape[1]
        Nv = value.shape[1]

        q = (
            self.projq(query)
            .reshape(B, Nq, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        k = (
            self.projk(key)
            .reshape(B, Nk, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )
        v = (
            self.projv(value)
            .reshape(B, Nv, self.num_heads, C // self.num_heads)
            .permute(0, 2, 1, 3)
        )

        q_type = q.dtype
        k_type = k.dtype
        if self.rope is not None:
            if qpos is not None:
                q = q.float()
                with torch.autocast(device_type="cuda", enabled=False):
                    q = self.rope(q, qpos)
                q = q.to(q_type)

            if kpos is not None:
                k = k.float()
                with torch.autocast(device_type="cuda", enabled=False):
                    k = self.rope(k, kpos)
                k = k.to(k_type)

        if return_attn:
            attn = (q @ k.transpose(-2, -1)) * self.scale
            attn_logits = attn.detach()
            attn = attn.softmax(dim=-1)
            attn = self.attn_drop(attn)
            x = (attn @ v).transpose(1, 2).reshape(B, Nq, C)
        else:
            x = (
                scaled_dot_product_attention(
                    query=q, key=k, value=v, dropout_p=self.attn_drop.p, scale=self.scale
                )
                .transpose(1, 2)
                .reshape(B, Nq, C)
            )

        x = self.proj(x)
        x = self.proj_drop(x)
        if return_attn:
            return x, attn_logits
        return x

# class CrossAttentionTemporal(nn.Module):

#     def __init__(
#         self, dim, rope=None, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0
#     ):
#         super().__init__()
#         self.num_heads = num_heads
#         head_dim = dim // num_heads
#         self.scale = head_dim**-0.5

#         self.projq = nn.Linear(dim, dim, bias=qkv_bias)
#         self.projk = nn.Linear(dim, dim, bias=qkv_bias)
#         self.projv = nn.Linear(dim, dim, bias=qkv_bias)
#         self.attn_drop = nn.Dropout(attn_drop)
#         self.proj = nn.Linear(dim, dim)
#         self.proj_drop = nn.Dropout(proj_drop)

#         self.rope = rope.float() if rope is not None else None

#     # main difference is that key,value are lists(sequences)
#     def forward(self, query, feat_history, qpos, kpos):
#         """
#         query: feature of shape [B,N,D]
#         feat_history: list where every feature has shape [B,N,D]
#         qpos: pos encoding(t,x,y) of tokens of shape [B,N,3], extra t for temporal encoding
#         kpos: list of pos encodings(t,x,y) of same shape [B,N,3]
#         """
#         B, Nq, C = query.shape
#         Nk = feat_history[0].shape[1]
#         Nv = feat_history[0].shape[1]

#         q = (
#             self.projq(query)
#             .reshape(B, Nq, self.num_heads, C // self.num_heads)
#             .permute(0, 2, 1, 3)
#         )

#         k, v = [], []

#         for feat in feat_history:


#             k_i = (
#                 self.projk(feat.to(self.projk.weight.dtype))
#                 .reshape(B, Nk, self.num_heads, C // self.num_heads)
#                 .permute(0, 2, 1, 3)
#             )

#             v_i = (
#                 self.projv(feat.to(self.projk.weight.dtype))
#                 .reshape(B, Nv, self.num_heads, C // self.num_heads)
#                 .permute(0, 2, 1, 3)
#             )

#             k.append(k_i)
#             v.append(v_i)

#         # cat along token dim
#         k = torch.cat(k, dim=2)
#         v = torch.cat(v, dim=2)


#         kpos = torch.cat(kpos, dim=1)

#         q_type = q.dtype
#         k_type = k.dtype
#         if self.rope is not None:
#             if qpos is not None:
#                 q = q.float()
#                 with torch.autocast(device_type="cuda", enabled=False):
#                     q = self.rope(q, qpos)
#                 q = q.to(q_type)

#             if kpos is not None:
#                 k = k.float()
#                 with torch.autocast(device_type="cuda", enabled=False):
#                     k = self.rope(k, kpos)
#                 k = k.to(k_type)

#         x = (
#             scaled_dot_product_attention(
#                 query=q, key=k, value=v, dropout_p=self.attn_drop.p, scale=self.scale
#             )
#             .transpose(1, 2)
#             .reshape(B, Nq, C)
#         )

#         x = self.proj(x)
#         x = self.proj_drop(x)
#         return x

class DecoderBlock(nn.Module):

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=nn.LayerNorm,
        norm_mem=True,
        rope=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(
            dim,
            rope=rope,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.cross_attn = CrossAttention(
            dim,
            rope=rope,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.norm3 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )
        self.norm_y = norm_layer(dim) if norm_mem else nn.Identity()

    def forward(self, x, y, xpos, ypos, return_attn=False):
        x = x + self.drop_path(self.attn(self.norm1(x), xpos))
        y_ = self.norm_y(y)
        if return_attn:
            cross_attn_output, cross_attn_logits = self.cross_attn(
                self.norm2(x), y_, y_, xpos, ypos, return_attn=True
            )
            x = x + self.drop_path(cross_attn_output)
            x = x + self.drop_path(self.mlp(self.norm3(x)))
            return x, y, cross_attn_logits
        x = x + self.drop_path(self.cross_attn(self.norm2(x), y_, y_, xpos, ypos))
        x = x + self.drop_path(self.mlp(self.norm3(x)))
        return x, y


# class PoseAdaLNDecoderBlock(DecoderBlock):
#     """Decoder block with zero-init global-pose AdaLN on the image/query stream."""

#     def __init__(self, *args, pose_adaln_dim=12, **kwargs):
#         super().__init__(*args, **kwargs)
#         dim = self.norm1.normalized_shape[0]
#         self.pose_adaln_mlp = nn.Sequential(
#             nn.Linear(pose_adaln_dim, dim),
#             nn.SiLU(),
#             nn.Linear(dim, 6 * dim),
#         )
#         nn.init.zeros_(self.pose_adaln_mlp[-1].weight)
#         nn.init.zeros_(self.pose_adaln_mlp[-1].bias)
#         self.last_adaln_stats = None
#         self.collect_adaln_diagnostics = True

#     @staticmethod
#     def _modulate(normed, shift, scale):
#         return normed * (1 + scale[:, None, :]) + shift[:, None, :]

#     def _adaln_params(self, x, pose_adaln_input=None, pose_adaln_present=None):
#         if pose_adaln_input is None:
#             self.last_adaln_stats = None
#             return None

#         mlp_dtype = self.pose_adaln_mlp[0].weight.dtype
#         params = self.pose_adaln_mlp(pose_adaln_input.to(device=x.device, dtype=mlp_dtype))
#         params = params.to(dtype=x.dtype)
#         if pose_adaln_present is None:
#             present = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
#         else:
#             present = pose_adaln_present.to(device=x.device, dtype=x.dtype).view(-1)
#         params = params * present[:, None]
#         shift1, scale1, shift2, scale2, shift3, scale3 = params.chunk(6, dim=-1)

#         if self.collect_adaln_diagnostics:
#             shifts = torch.stack([shift1, shift2, shift3], dim=1)
#             scales = torch.stack([scale1, scale2, scale3], dim=1)
#             self.last_adaln_stats = {
#                 "shift_norm": shifts.detach().float().norm(dim=-1).mean(dim=-1),
#                 "scale_norm": scales.detach().float().norm(dim=-1).mean(dim=-1),
#                 "present": present.detach().float(),
#             }
#         else:
#             self.last_adaln_stats = None

#         return shift1, scale1, shift2, scale2, shift3, scale3

#     def _adaln_norm(self, norm, x, params, offset):
#         if params is None:
#             return norm(x)
#         shift = params[offset]
#         scale = params[offset + 1]
#         return self._modulate(norm(x), shift, scale)

#     def forward(
#         self,
#         x,
#         y,
#         xpos,
#         ypos,
#         pose_adaln_input=None,
#         pose_adaln_present=None,
#         return_attn=False,
#     ):
#         adaln_params = self._adaln_params(
#             x,
#             pose_adaln_input=pose_adaln_input,
#             pose_adaln_present=pose_adaln_present,
#         )
#         norm1_x = self._adaln_norm(self.norm1, x, adaln_params, 0)
#         x = x + self.drop_path(self.attn(norm1_x, xpos))
#         norm2_x = self._adaln_norm(self.norm2, x, adaln_params, 2)
#         y_ = self.norm_y(y)
#         if return_attn:
#             cross_attn_output, cross_attn_logits = self.cross_attn(
#                 norm2_x, y_, y_, xpos, ypos, return_attn=True
#             )
#             x = x + self.drop_path(cross_attn_output)
#             norm3_x = self._adaln_norm(self.norm3, x, adaln_params, 4)
#             x = x + self.drop_path(self.mlp(norm3_x))
#             return x, y, cross_attn_logits
#         x = x + self.drop_path(self.cross_attn(norm2_x, y_, y_, xpos, ypos))
#         norm3_x = self._adaln_norm(self.norm3, x, adaln_params, 4)
#         x = x + self.drop_path(self.mlp(norm3_x))
#         return x, y

# class ConditionedDecoderBlock(nn.Module):
#     """
#     Usual decoder block with ability to 
#     add extra information after SA+CA blocks
#     """

#     def __init__(
#         self,
#         dim,
#         num_heads,
#         mlp_ratio=4.0,
#         qkv_bias=False,
#         drop=0.0,
#         attn_drop=0.0,
#         drop_path=0.0,
#         act_layer=nn.GELU,
#         norm_layer=nn.LayerNorm,
#         norm_mem=True,
#         rope=None,
#     ):
#         super().__init__()
#         self.norm1 = norm_layer(dim)
#         self.attn = Attention(
#             dim,
#             rope=rope,
#             num_heads=num_heads,
#             qkv_bias=qkv_bias,
#             attn_drop=attn_drop,
#             proj_drop=drop,
#         )
#         self.cross_attn = CrossAttention(
#             dim,
#             rope=rope,
#             num_heads=num_heads,
#             qkv_bias=qkv_bias,
#             attn_drop=attn_drop,
#             proj_drop=drop,
#         )
#         self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         self.norm3 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(
#             in_features=dim,
#             hidden_features=mlp_hidden_dim,
#             act_layer=act_layer,
#             drop=drop,
#         )
#         self.norm_y = norm_layer(dim) if norm_mem else nn.Identity()

#         # self.mlp_pose = Mlp(
#         #     in_features=dim,
#         #     hidden_features=mlp_hidden_dim,
#         #     act_layer=act_layer,
#         #     drop=drop
#         # )

#     def forward(self, x, y, pose_emb, xpos, ypos):

#         # print(f"x[:,:1].shape: {x[:,:1].shape}")
#         # print(f"pose_emb.shape: {pose_emb.shape}")
#         # exit()


#         x = x + self.drop_path(self.attn(self.norm1(x), xpos))
#         y_ = self.norm_y(y)
#         x = x + self.drop_path(self.cross_attn(self.norm2(x), y_, y_, xpos, ypos))
#         if pose_emb is not None:
#             x[:,:1] = x[:,:1] + pose_emb
#         x = x + self.drop_path(self.mlp(self.norm3(x)))
#         return x, y


# class CustomDecoderBlock(nn.Module):

#     def __init__(
#         self,
#         dim,
#         num_heads,
#         mlp_ratio=4.0,
#         qkv_bias=False,
#         drop=0.0,
#         attn_drop=0.0,
#         drop_path=0.0,
#         act_layer=nn.GELU,
#         norm_layer=nn.LayerNorm,
#         norm_mem=True,
#         rope=None,
#     ):
#         super().__init__()
#         self.norm1 = norm_layer(dim)
#         self.attn = Attention(
#             dim,
#             rope=rope,
#             num_heads=num_heads,
#             qkv_bias=qkv_bias,
#             attn_drop=attn_drop,
#             proj_drop=drop,
#         )
#         self.cross_attn = CrossAttention(
#             dim,
#             rope=rope,
#             num_heads=num_heads,
#             qkv_bias=qkv_bias,
#             attn_drop=attn_drop,
#             proj_drop=drop,
#         )
#         self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
#         self.norm2 = norm_layer(dim)
#         self.norm3 = norm_layer(dim)
#         mlp_hidden_dim = int(dim * mlp_ratio)
#         self.mlp = Mlp(
#             in_features=dim,
#             hidden_features=mlp_hidden_dim,
#             act_layer=act_layer,
#             drop=drop,
#         )
#         self.norm_y = norm_layer(dim) if norm_mem else nn.Identity()
#         self.norm_z = norm_layer(dim) if norm_mem else nn.Identity()

#     def forward(self, x, y, z, xpos, ypos):
#         x = x + self.drop_path(self.attn(self.norm1(x), xpos))
#         y_ = self.norm_y(y)
#         z_ = self.norm_z(z)
#         x = x + self.drop_path(self.cross_attn(self.norm2(x), y_, z_, xpos, ypos))
#         x = x + self.drop_path(self.mlp(self.norm3(x)))
#         return x, y


class ModLN(nn.Module):
    """
    Modulation with adaLN.

    References:
    DiT: https://github.com/facebookresearch/DiT/blob/main/models.py#L101
    """

    def __init__(self, inner_dim: int, mod_dim: int, eps: float):
        super().__init__()
        self.norm = nn.LayerNorm(inner_dim, eps=eps)
        self.mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(mod_dim, inner_dim * 2),
        )

    @staticmethod
    def modulate(x, shift, scale):

        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, mod: torch.Tensor) -> torch.Tensor:
        shift, scale = self.mlp(mod).chunk(2, dim=-1)  # [N, D]
        return self.modulate(self.norm(x), shift, scale)  # [N, L, D]


class ConditionModulationBlock(nn.Module):

    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        drop=0.0,
        attn_drop=0.0,
        drop_path=0.0,
        act_layer=nn.GELU,
        norm_layer=partial(ModLN, eps=1e-6),
        rope=None,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim, dim)
        self.attn = Attention(
            dim,
            rope=rope,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim, dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=mlp_hidden_dim,
            act_layer=act_layer,
            drop=drop,
        )

    def forward(self, x, mod, xpos):
        x = x + self.drop_path(self.attn(self.norm1(x, mod), xpos))
        x = x + self.drop_path(self.mlp(self.norm2(x, mod)))
        return x


class PositionGetter(object):
    """return positions of patches"""

    def __init__(self):
        self.cache_positions = {}

    def __call__(self, b, h, w, device):
        if not (h, w) in self.cache_positions:
            x = torch.arange(w, device=device)
            y = torch.arange(h, device=device)
            self.cache_positions[h, w] = torch.cartesian_prod(y, x)  # (h, w, 2)
        pos = self.cache_positions[h, w].view(1, h * w, 2).expand(b, -1, 2).clone()
        return pos


class PatchEmbed(nn.Module):
    """just adding _init_weights + position getter compared to timm.models.layers.patch_embed.PatchEmbed"""

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_chans=3,
        embed_dim=768,
        norm_layer=None,
        flatten=True,
    ):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.flatten = flatten

        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=patch_size, stride=patch_size
        )
        self.norm = norm_layer(embed_dim) if norm_layer else nn.Identity()

        self.position_getter = PositionGetter()

    def forward(self, x):
        B, C, H, W = x.shape
        torch._assert(
            H == self.img_size[0],
            f"Input image height ({H}) doesn't match model ({self.img_size[0]}).",
        )
        torch._assert(
            W == self.img_size[1],
            f"Input image width ({W}) doesn't match model ({self.img_size[1]}).",
        )
        x = self.proj(x)
        pos = self.position_getter(B, x.size(2), x.size(3), x.device)
        if self.flatten:
            x = x.flatten(2).transpose(1, 2)  # BCHW -> BNC
        x = self.norm(x)
        return x, pos

    def _init_weights(self):
        w = self.proj.weight.data
        torch.nn.init.xavier_uniform_(w.view([w.shape[0], -1]))


if __name__ == "__main__":
    import os
    import sys

    sys.path.append(os.path.dirname(os.path.dirname(__file__)))
    import dust3r.utils.path_to_croco
    from models.pos_embed import get_2d_sincos_pos_embed, RoPE2D
    from functools import partial
    from torch.utils.checkpoint import checkpoint

    torch.manual_seed(0)

    enc_blocks_ray_map = (
        nn.ModuleList(
            [
                Block(
                    768,
                    16,
                    4,
                    qkv_bias=True,
                    norm_layer=partial(nn.LayerNorm, eps=1e-6),
                    rope=RoPE2D(100),
                )
                for _ in range(2)
            ]
        )
        .cuda()
        .train()
    )

    x = torch.randn(2, 196, 768, requires_grad=True).cuda()
    xpos = torch.arange(0, 196).unsqueeze(0).unsqueeze(-1).repeat(2, 1, 2).cuda().long()
    enc_blocks_ray_map.zero_grad()
    for blk in enc_blocks_ray_map:

        x = checkpoint(blk, x, xpos)
    enc_blocks_ray_map.zero_grad()
    x.sum().backward()

    grad_not_checkpointed = {}
    for name, param in enc_blocks_ray_map.named_parameters():
        grad_not_checkpointed[name] = param.grad.data.clone()
        print(name, grad_not_checkpointed[name])
        break
