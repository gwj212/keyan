"""Patch-structured autoencoder for complete foreground Teacher Gaussians."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from teacher_latent_transformer import CrossAttentionBlock


class TeacherGaussianPatchAutoencoder(nn.Module):
    """Compress a complete Teacher object and decode local Gaussian patches.

    Global learned patch queries predict movable surface centres.  Each patch
    expands into local slots, avoiding both a rigid voxel lattice and an
    unstructured global point-query decoder.
    """

    def __init__(
        self,
        point_dim: int = 14,
        model_dim: int = 512,
        latent_tokens: int = 128,
        patch_count: int = 256,
        slots_per_patch: int = 32,
        heads: int = 8,
        encoder_depth: int = 10,
        decoder_depth: int = 4,
        extent: float = 1.6,
    ):
        super().__init__()
        self.patch_count = int(patch_count)
        self.slots_per_patch = int(slots_per_patch)
        self.extent = float(extent)
        self.point_embed = nn.Sequential(
            nn.Linear(point_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.latent_queries = nn.Parameter(
            torch.randn(1, latent_tokens, model_dim) * model_dim**-0.5
        )
        self.encoder_cross = CrossAttentionBlock(model_dim, heads)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=encoder_depth,
            norm=nn.LayerNorm(model_dim),
        )
        self.patch_queries = nn.Parameter(
            torch.randn(1, patch_count, model_dim) * model_dim**-0.5
        )
        self.decoder = nn.ModuleList(
            CrossAttentionBlock(model_dim, heads) for _ in range(decoder_depth)
        )
        self.patch_norm = nn.LayerNorm(model_dim)
        self.patch_center_head = nn.Linear(model_dim, 3)
        self.patch_radius_head = nn.Linear(model_dim, 1)
        self.slot_embeddings = nn.Parameter(
            torch.randn(1, 1, slots_per_patch, model_dim) * model_dim**-0.5
        )
        self.slot_mlp = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )
        # offset(3), log-scale(3), opacity(1), rgb(3), quaternion(4)
        self.gaussian_head = nn.Linear(model_dim, 14)
        nn.init.constant_(self.patch_radius_head.bias, -1.5)

    @property
    def output_count(self) -> int:
        return self.patch_count * self.slots_per_patch

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        context = self.point_embed(points)
        latent = self.latent_queries.expand(points.shape[0], -1, -1)
        latent = self.encoder_cross(latent, context)
        return self.encoder(latent)

    def decode(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        patches = self.patch_queries.expand(latent.shape[0], -1, -1)
        for block in self.decoder:
            patches = block(patches, latent)
        patches = self.patch_norm(patches)
        centers = self.extent * torch.tanh(self.patch_center_head(patches))
        radii = 0.015 + 0.45 * torch.sigmoid(self.patch_radius_head(patches))
        slots = patches[:, :, None, :] + self.slot_embeddings
        slots = slots + self.slot_mlp(slots)
        raw = self.gaussian_head(slots)
        xyz = centers[:, :, None, :] + radii[:, :, None, :] * torch.tanh(raw[..., :3])
        log_scale = -9.0 + 8.0 * torch.sigmoid(raw[..., 3:6])
        opacity = torch.sigmoid(raw[..., 6:7])
        rgb = torch.sigmoid(raw[..., 7:10])
        quaternion = F.normalize(raw[..., 10:14], dim=-1, eps=1e-6)

        def flatten(value):
            return value.reshape(value.shape[0], -1, value.shape[-1])

        return {
            "xyz": flatten(xyz),
            "log_scale": flatten(log_scale),
            "opacity": flatten(opacity),
            "rgb": flatten(rgb),
            "quaternion": flatten(quaternion),
            "patch_centers": centers,
            "patch_radii": radii,
            "latent": latent,
        }

    def forward(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.decode(self.encode(points))
