"""Grouped local-surface Gaussian autoencoder.

Unlike a global free-query decoder, every token owns an explicit FPS surface
centre and may emit only a small bounded local chart around that centre.  This
prevents the central-density collapse observed in previous Teacher priors and
provides the token contract needed by later masked-surface completion.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class TeacherLocalSurfaceAutoencoder(nn.Module):
    def __init__(
        self,
        point_dim: int = 14,
        model_dim: int = 128,
        slots_per_group: int = 8,
        heads: int = 8,
        depth: int = 4,
        architecture_version: str = "v2",
    ):
        super().__init__()
        self.slots_per_group = int(slots_per_group)
        self.architecture_version = str(architecture_version)
        self.point_encoder = nn.Sequential(
            nn.Linear(point_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )
        self.position_encoder = nn.Sequential(
            nn.Linear(4, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(model_dim)
        )
        self.slot_embeddings = nn.Parameter(
            torch.randn(1, 1, slots_per_group, model_dim) * model_dim**-0.5
        )
        if self.architecture_version == "v2_local_cross_attention":
            # A single max-pooled group token preserved topology in v2, but it
            # discarded which of the eight local Teacher splats owned each
            # colour/scale/opacity.  Slot-to-point cross attention restores
            # that correspondence while retaining a compact global token.
            self.local_cross_attention = nn.MultiheadAttention(
                model_dim, heads, dropout=0.0, batch_first=True
            )
            self.slot_trunk = nn.Sequential(
                nn.LayerNorm(model_dim),
                nn.Linear(model_dim, model_dim * 2),
                nn.GELU(),
                nn.Linear(model_dim * 2, model_dim),
                nn.GELU(),
            )
            # Separate heads prevent appearance gradients from corrupting the
            # already stable local surface geometry.
            self.geometry_head = nn.Linear(model_dim, 3)
            self.attribute_head = nn.Linear(model_dim, 11)
        else:
            self.decoder = nn.Sequential(
                nn.LayerNorm(model_dim),
                nn.Linear(model_dim, model_dim * 2),
                nn.GELU(),
                nn.Linear(model_dim * 2, model_dim),
                nn.GELU(),
                # local xyz(3), global normalized log-scale(3), opacity(1),
                # RGB(3), quaternion(4)
                nn.Linear(model_dim, 14),
            )

    def encode(self, local_features, centers, radii):
        per_point = self.point_encoder(local_features)
        token = per_point.amax(dim=2)
        position = torch.cat((centers, radii), dim=-1)
        return self.context(token + self.position_encoder(position))

    def decode(self, tokens, centers, radii, local_points=None):
        slots = tokens[:, :, None, :] + self.slot_embeddings
        if self.architecture_version == "v2_local_cross_attention":
            if local_points is None:
                raise ValueError("local_points are required by v2 local cross attention")
            batch, groups, count, dim = local_points.shape
            query = slots.reshape(batch * groups, self.slots_per_group, dim)
            key_value = local_points.reshape(batch * groups, count, dim)
            attended, _ = self.local_cross_attention(
                query, key_value, key_value, need_weights=False
            )
            hidden = self.slot_trunk(query + attended).reshape(
                batch, groups, self.slots_per_group, dim
            )
            raw_xyz = self.geometry_head(hidden)
            raw_attributes = self.attribute_head(hidden)
            local_xyz = torch.tanh(raw_xyz)
            raw_scale = raw_attributes[..., :3]
            raw_opacity = raw_attributes[..., 3:4]
            raw_rgb = raw_attributes[..., 4:7]
            raw_quaternion = raw_attributes[..., 7:11]
        else:
            raw = self.decoder(slots)
            local_xyz = torch.tanh(raw[..., :3])
            raw_scale = raw[..., 3:6]
            raw_opacity = raw[..., 6:7]
            raw_rgb = raw[..., 7:10]
            raw_quaternion = raw[..., 10:14]
        # One exact surface anchor per group makes global/topological collapse
        # impossible; the remaining slots learn the bounded local chart.
        local_xyz = torch.cat(
            (torch.zeros_like(local_xyz[:, :, :1]), local_xyz[:, :, 1:]), dim=2
        )
        xyz = centers[:, :, None, :] + radii[:, :, None, :] * local_xyz
        log_scale = -9.0 + 8.0 * torch.sigmoid(raw_scale)
        opacity = torch.sigmoid(raw_opacity)
        rgb = torch.sigmoid(raw_rgb)
        quaternion = F.normalize(raw_quaternion, dim=-1, eps=1e-6)

        def flatten(value):
            return value.reshape(value.shape[0], -1, value.shape[-1])

        return {
            "xyz_grouped": xyz,
            "log_scale_grouped": log_scale,
            "opacity_grouped": opacity,
            "rgb_grouped": rgb,
            "quaternion_grouped": quaternion,
            "xyz": flatten(xyz),
            "log_scale": flatten(log_scale),
            "opacity": flatten(opacity),
            "rgb": flatten(rgb),
            "quaternion": flatten(quaternion),
            "tokens": tokens,
            "centers": centers,
            "radii": radii,
        }

    def forward(self, local_features, centers, radii):
        per_point = self.point_encoder(local_features)
        token = per_point.amax(dim=2)
        position = torch.cat((centers, radii), dim=-1)
        tokens = self.context(token + self.position_encoder(position))
        return self.decode(tokens, centers, radii, per_point)
