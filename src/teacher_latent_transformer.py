"""Compressed Transformer autoencoder for official uCO3D Teacher Gaussians.

The module deliberately uses Perceiver-style cross attention: a small latent
array attends to a much larger Teacher splat set.  This avoids the quadratic
memory cost of applying self attention to every Gaussian while still learning
a scene-level 3D representation that can later be predicted from VGGT tokens.
"""

from __future__ import annotations

import torch
from torch import nn


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            dim, heads, batch_first=True, dropout=0.0
        )
        hidden = int(dim * mlp_ratio)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        normalized_query = self.query_norm(query)
        normalized_context = self.context_norm(context)
        update = self.attention(
            normalized_query,
            normalized_context,
            normalized_context,
            need_weights=False,
        )[0]
        query = query + update
        return query + self.mlp(self.mlp_norm(query))


class TeacherLatentTransformer(nn.Module):
    """Encode many Teacher splats and decode one unified Gaussian set."""

    def __init__(
        self,
        point_feature_dim: int = 10,
        model_dim: int = 384,
        latent_tokens: int = 128,
        output_queries: int = 2048,
        heads: int = 8,
        latent_depth: int = 8,
        decoder_depth: int = 2,
    ):
        super().__init__()
        self.model_dim = int(model_dim)
        self.output_queries = int(output_queries)
        self.point_embed = nn.Sequential(
            nn.Linear(point_feature_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.latents = nn.Parameter(
            torch.randn(1, latent_tokens, model_dim) * (model_dim ** -0.5)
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
        self.queries = nn.Parameter(
            torch.randn(1, output_queries, model_dim) * (model_dim ** -0.5)
        )
        self.decoder = nn.ModuleList(
            CrossAttentionBlock(model_dim, heads) for _ in range(decoder_depth)
        )
        self.output_norm = nn.LayerNorm(model_dim)
        # xyz(3), normalized log-scale(3), opacity logit(1), RGB logit(3)
        self.output_head = nn.Linear(model_dim, 10)

    def encode(self, points: torch.Tensor) -> torch.Tensor:
        context = self.point_embed(points)
        latents = self.latents.expand(points.shape[0], -1, -1)
        latents = self.encoder_cross(latents, context)
        return self.latent_transformer(latents)

    def decode(self, latents: torch.Tensor) -> dict[str, torch.Tensor]:
        queries = self.queries.expand(latents.shape[0], -1, -1)
        for block in self.decoder:
            queries = block(queries, latents)
        raw = self.output_head(self.output_norm(queries))
        return {
            "xyz": 1.25 * torch.tanh(raw[..., :3]),
            "log_scale": -7.0 + 6.0 * torch.sigmoid(raw[..., 3:6]),
            "opacity": torch.sigmoid(raw[..., 6:7]),
            "rgb": torch.sigmoid(raw[..., 7:10]),
        }

    def forward(self, points: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.decode(self.encode(points))

