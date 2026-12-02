"""Hierarchical local-anchor decoder for uCO3D Teacher Gaussians."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from teacher_latent_transformer import CrossAttentionBlock


class TeacherSparseVoxelTransformer(nn.Module):
    """Compress a Teacher set, then decode one local Gaussian per voxel.

    Unlike free learned queries, every output is anchored to one voxel and its
    xyz residual is bounded by half a voxel.  Queries therefore cannot collapse
    into a single central cloud.
    """

    def __init__(
        self,
        point_feature_dim: int = 13,
        model_dim: int = 384,
        latent_tokens: int = 128,
        grid_resolution: int = 24,
        grid_extent: float = 1.5,
        heads: int = 8,
        latent_depth: int = 8,
        decoder_depth: int = 2,
    ):
        super().__init__()
        self.grid_resolution = int(grid_resolution)
        self.grid_extent = float(grid_extent)
        self.voxel_size = 2.0 * self.grid_extent / self.grid_resolution
        self.point_embed = nn.Sequential(
            nn.Linear(point_feature_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.latents = nn.Parameter(
            torch.randn(1, latent_tokens, model_dim) * model_dim ** -0.5
        )
        self.encoder_cross = CrossAttentionBlock(model_dim, heads)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.latent_transformer = nn.TransformerEncoder(
            layer, num_layers=latent_depth, norm=nn.LayerNorm(model_dim)
        )

        half = self.voxel_size / 2.0
        axis = torch.linspace(
            -self.grid_extent + half,
            self.grid_extent - half,
            self.grid_resolution,
        )
        grid = torch.stack(
            torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
        ).reshape(-1, 3)
        self.register_buffer("voxel_centers", grid, persistent=True)
        frequencies = 2.0 ** torch.arange(4).float() * math.pi
        self.register_buffer("position_frequencies", frequencies, persistent=False)
        position_dim = 3 + 3 * 4 * 2
        self.position_embed = nn.Sequential(
            nn.Linear(position_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.decoder = nn.ModuleList(
            CrossAttentionBlock(model_dim, heads) for _ in range(decoder_depth)
        )
        self.output_norm = nn.LayerNorm(model_dim)
        # occupancy, density, xyz residual, log-scale, opacity, rgb,
        # quaternion, and an explicit surface normal.
        self.output_head = nn.Linear(model_dim, 19)

    def position_features(self) -> torch.Tensor:
        angles = self.voxel_centers[:, :, None] * self.position_frequencies[None, None]
        return torch.cat(
            (self.voxel_centers, torch.sin(angles).flatten(1), torch.cos(angles).flatten(1)),
            dim=1,
        )

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        context = self.point_embed(points)
        latents = self.latents.expand(points.shape[0], -1, -1)
        latents = self.encoder_cross(latents, context)
        return self.latent_transformer(latents)

    def decode(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
        queries = self.position_embed(self.position_features())
        queries = queries[None].expand(latents.shape[0], -1, -1)
        for block in self.decoder:
            queries = block(queries, latents)
        raw = self.output_head(self.output_norm(queries))
        quaternion = F.normalize(raw[..., 12:16], dim=-1, eps=1e-6)
        normal = F.normalize(raw[..., 16:19], dim=-1, eps=1e-6)
        return {
            "occupancy_logits": raw[..., 0],
            "density": F.softplus(raw[..., 1]),
            "xyz": self.voxel_centers[None]
            + 0.5 * self.voxel_size * torch.tanh(raw[..., 2:5]),
            "log_scale": -9.0 + 8.0 * torch.sigmoid(raw[..., 5:8]),
            "opacity": torch.sigmoid(raw[..., 8:9]),
            "rgb": torch.sigmoid(raw[..., 9:12]),
            "quaternion": quaternion,
            "normal": normal,
        }

    def forward(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.decode(self.encode(points))

