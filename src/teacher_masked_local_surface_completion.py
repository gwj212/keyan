"""Visibility-masked local Gaussian completion with fixed surface ownership.

Visible groups are encoded from their real local Gaussian parameters. Hidden
groups receive only a mask token and their proposed 3D centre/radius. The model
must infer the eight local Gaussian parameters from visible context. At render
time visible Teacher/VGGT Gaussians are copied unchanged and only hidden groups
are emitted by this module.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TeacherMaskedLocalSurfaceCompletion(nn.Module):
    def __init__(self, point_dim=14, model_dim=128, slots_per_group=8, heads=8, depth=4):
        super().__init__()
        self.slots_per_group = int(slots_per_group)
        self.point_encoder = nn.Sequential(
            nn.Linear(point_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, model_dim), nn.GELU(),
        )
        self.position_encoder = nn.Sequential(
            nn.Linear(4, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim),
        )
        self.k_encoder = nn.Sequential(
            nn.Linear(1, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim),
        )
        self.mask_token = nn.Parameter(torch.randn(1, 1, model_dim) * model_dim**-0.5)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=heads, dim_feedforward=model_dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(model_dim)
        )
        self.slot_embeddings = nn.Parameter(
            torch.randn(1, 1, slots_per_group, model_dim) * model_dim**-0.5
        )
        self.slot_trunk = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim * 2), nn.GELU(),
            nn.Linear(model_dim * 2, model_dim), nn.GELU(),
        )
        self.geometry_head = nn.Linear(model_dim, 3)
        self.attribute_head = nn.Linear(model_dim, 11)

    def forward(self, local_features, centers, radii, visible_mask, k):
        per_point = self.point_encoder(local_features)
        visible_token = per_point.amax(dim=2)
        mask = self.mask_token.expand_as(visible_token)
        content = torch.where(visible_mask[..., None], visible_token, mask)
        position = self.position_encoder(torch.cat((centers, radii), dim=-1))
        k_value = torch.as_tensor(k, device=centers.device, dtype=centers.dtype)
        if k_value.ndim == 0:
            k_value = k_value[None]
        k_value = (k_value / 8.0).reshape(-1, 1, 1)
        tokens = self.context(content + position + self.k_encoder(k_value))
        hidden = self.slot_trunk(tokens[:, :, None, :] + self.slot_embeddings)
        local_xyz = torch.tanh(self.geometry_head(hidden))
        local_xyz = torch.cat((torch.zeros_like(local_xyz[:, :, :1]), local_xyz[:, :, 1:]), dim=2)
        attributes = self.attribute_head(hidden)
        xyz = centers[:, :, None, :] + radii[:, :, None, :] * local_xyz
        log_scale = -9.0 + 8.0 * torch.sigmoid(attributes[..., :3])
        opacity = torch.sigmoid(attributes[..., 3:4])
        rgb = torch.sigmoid(attributes[..., 4:7])
        quaternion = F.normalize(attributes[..., 7:11], dim=-1, eps=1e-6)

        def flatten(value):
            return value.reshape(value.shape[0], -1, value.shape[-1])

        return {
            "xyz_grouped": xyz, "log_scale_grouped": log_scale,
            "opacity_grouped": opacity, "rgb_grouped": rgb,
            "quaternion_grouped": quaternion,
            "xyz": flatten(xyz), "log_scale": flatten(log_scale),
            "opacity": flatten(opacity), "rgb": flatten(rgb),
            "quaternion": flatten(quaternion), "tokens": tokens,
        }
