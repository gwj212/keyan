"""Visibility-conditioned latent decoder for complete uCO3D Gaussian scenes.

The module is intentionally independent from VGGT.  It is the mechanism gate
that must prove that a partial Teacher surface can be expanded into a complete
object (and, when available, the Teacher background) before image features are
asked to predict the same latent representation.
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class CrossAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.query_norm = nn.LayerNorm(dim)
        self.context_norm = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        hidden = int(dim * mlp_ratio)
        self.mlp_norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, query: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        q = self.query_norm(query)
        c = self.context_norm(context)
        update = self.attention(q, c, c, need_weights=False)[0]
        query = query + update
        return query + self.mlp(self.mlp_norm(query))


class PointSetEncoder(nn.Module):
    def __init__(
        self,
        point_dim: int,
        context_dim: int,
        model_dim: int,
        latent_tokens: int,
        heads: int,
        depth: int,
    ):
        super().__init__()
        self.point_embed = nn.Sequential(
            nn.Linear(point_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.context_embed = nn.Sequential(
            nn.Linear(context_dim, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim)
        )
        self.latents = nn.Parameter(torch.randn(1, latent_tokens, model_dim) * model_dim**-0.5)
        self.cross = CrossAttentionBlock(model_dim, heads)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            activation="gelu",
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(model_dim)
        )

    def forward(self, points: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        point_tokens = self.point_embed(points)
        context_token = self.context_embed(context)[:, None]
        tokens = torch.cat((context_token, point_tokens), dim=1)
        latent = self.latents.expand(points.shape[0], -1, -1)
        return self.transformer(self.cross(latent, tokens))


class HierarchicalGaussianDecoder(nn.Module):
    """Decode root/child queries with learned existence and split allocation."""

    def __init__(
        self,
        model_dim: int,
        heads: int,
        decoder_depth: int,
        object_roots: int,
        background_roots: int,
        children_per_root: int,
        object_extent: float = 1.75,
        background_extent: float = 8.0,
    ):
        super().__init__()
        self.object_roots = int(object_roots)
        self.background_roots = int(background_roots)
        self.children_per_root = int(children_per_root)
        self.object_extent = float(object_extent)
        self.background_extent = float(background_extent)
        roots = self.object_roots + self.background_roots
        self.root_queries = nn.Parameter(torch.randn(1, roots, model_dim) * model_dim**-0.5)
        self.root_blocks = nn.ModuleList(
            CrossAttentionBlock(model_dim, heads) for _ in range(decoder_depth)
        )
        self.child_embeddings = nn.Parameter(
            torch.randn(1, 1, children_per_root, model_dim) * model_dim**-0.5
        )
        self.child_mlp = nn.Sequential(
            nn.LayerNorm(model_dim),
            nn.Linear(model_dim, model_dim * 2),
            nn.GELU(),
            nn.Linear(model_dim * 2, 16),
        )
        self.count_head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, 2)
        )

    @property
    def object_queries(self) -> int:
        return self.object_roots * self.children_per_root

    @property
    def background_queries(self) -> int:
        return self.background_roots * self.children_per_root

    def forward(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        roots = self.root_queries.expand(latent.shape[0], -1, -1)
        for block in self.root_blocks:
            roots = block(roots, latent)
        children = roots[:, :, None] + self.child_embeddings
        raw = self.child_mlp(children).flatten(1, 2)
        branch = torch.cat(
            (
                torch.zeros(self.object_queries, device=raw.device, dtype=torch.long),
                torch.ones(self.background_queries, device=raw.device, dtype=torch.long),
            )
        )
        branch_batch = branch[None].expand(raw.shape[0], -1)
        extent = torch.where(
            branch_batch == 0,
            raw.new_full(branch_batch.shape, self.object_extent),
            raw.new_full(branch_batch.shape, self.background_extent),
        )
        xyz = extent[..., None] * torch.tanh(raw[..., :3])
        # Background splats may be larger, but both branches keep a finite floor.
        scale_bias = torch.where(branch_batch == 0, -6.0, -4.5)
        scale_span = torch.where(branch_batch == 0, 5.0, 5.5)
        log_scale = scale_bias[..., None] + scale_span[..., None] * torch.sigmoid(raw[..., 3:6])
        quaternion = F.normalize(raw[..., 6:10], dim=-1, eps=1e-6)
        opacity = torch.sigmoid(raw[..., 10:11])
        rgb = torch.sigmoid(raw[..., 11:14])
        presence_logit = raw[..., 14]
        # Child zero is the unsplit parent; later children implement learned split/clone.
        split_logit = raw[..., 15]
        pooled_object = roots[:, : self.object_roots].mean(dim=1)
        pooled_background = roots[:, self.object_roots :].mean(dim=1)
        predicted_log_count = self.count_head(torch.stack((pooled_object, pooled_background), dim=1))
        predicted_log_count = predicted_log_count.diagonal(dim1=1, dim2=2)
        maximum_log_count = predicted_log_count.new_tensor(
            [
                math.log1p(float(self.object_queries)),
                math.log1p(float(self.background_queries)),
            ]
        )
        predicted_log_count = maximum_log_count[None] * torch.sigmoid(predicted_log_count)
        return {
            "xyz": xyz,
            "log_scale": log_scale,
            "quaternion": quaternion,
            "opacity": opacity,
            "rgb": rgb,
            "presence_logit": presence_logit,
            "split_logit": split_logit,
            "branch_id": branch_batch,
            "predicted_log_count": predicted_log_count,
        }


class VisibilityConditionedTeacherTransformer(nn.Module):
    """Partial/full Teacher encoders with a shared complete-scene decoder."""

    def __init__(
        self,
        point_dim: int = 16,
        context_dim: int = 4,
        model_dim: int = 512,
        latent_tokens: int = 192,
        heads: int = 8,
        encoder_depth: int = 10,
        decoder_depth: int = 4,
        object_roots: int = 1024,
        background_roots: int = 512,
        children_per_root: int = 4,
    ):
        super().__init__()
        encoder_args = dict(
            point_dim=point_dim,
            context_dim=context_dim,
            model_dim=model_dim,
            latent_tokens=latent_tokens,
            heads=heads,
            depth=encoder_depth,
        )
        self.prior_encoder = PointSetEncoder(**encoder_args)
        self.posterior_encoder = PointSetEncoder(**encoder_args)
        self.geometry_projection = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim)
        )
        self.appearance_projection = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim)
        )
        self.decoder = HierarchicalGaussianDecoder(
            model_dim=model_dim,
            heads=heads,
            decoder_depth=decoder_depth,
            object_roots=object_roots,
            background_roots=background_roots,
            children_per_root=children_per_root,
        )

    def encode_prior(self, partial: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.prior_encoder(partial, context)

    def encode_posterior(self, complete: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        return self.posterior_encoder(complete, context)

    def decode(self, latent: torch.Tensor) -> dict[str, torch.Tensor]:
        # Geometry and appearance stay explicit even though the shared decoder
        # can exchange information between them.
        geometry = self.geometry_projection(latent)
        appearance = self.appearance_projection(latent)
        return self.decoder(geometry + appearance)

    def forward(self, partial: torch.Tensor, context: torch.Tensor) -> dict[str, torch.Tensor]:
        return self.decode(self.encode_prior(partial, context))
