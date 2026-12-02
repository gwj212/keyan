"""Rectified-flow refinement of missing local-surface token centres.

This module deliberately predicts surface-token centres rather than free
Gaussians.  AdaPoinTr proposals provide a coarse, object-aware initialization;
visible local Teacher/VGGT tokens provide immutable context.  A later local
surface decoder turns accepted centres into small Gaussian charts.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


def sinusoidal_time_embedding(time: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    frequency = torch.exp(
        torch.arange(half, device=time.device, dtype=time.dtype)
        * (-math.log(10_000.0) / max(half - 1, 1))
    )
    phase = time[:, None] * frequency[None] * 1_000.0
    value = torch.cat((torch.sin(phase), torch.cos(phase)), dim=-1)
    if value.shape[-1] < dim:
        value = F.pad(value, (0, dim - value.shape[-1]))
    return value


class SurfaceTokenRectifiedFlow(nn.Module):
    """Conditioned flow over candidate missing-surface token centres."""

    def __init__(
        self,
        point_dim: int = 14,
        model_dim: int = 192,
        heads: int = 8,
        depth: int = 4,
    ):
        super().__init__()
        self.model_dim = int(model_dim)
        self.visible_point_encoder = nn.Sequential(
            nn.Linear(point_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
        )
        self.visible_position_encoder = nn.Sequential(
            nn.Linear(4, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim)
        )
        # proposal xyz, current noisy xyz, proposal radius, known-free flag,
        # distance to visible support, and normalized K.
        self.candidate_encoder = nn.Sequential(
            nn.Linear(10, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.time_encoder = nn.Sequential(
            nn.Linear(model_dim, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim)
        )
        layer = nn.TransformerDecoderLayer(
            d_model=model_dim,
            nhead=heads,
            dim_feedforward=model_dim * 4,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.flow = nn.TransformerDecoder(
            layer, num_layers=depth, norm=nn.LayerNorm(model_dim)
        )
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, 3),
        )
        self.radius_head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim // 2), nn.GELU(),
            nn.Linear(model_dim // 2, 1),
        )
        self.existence_head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim // 2), nn.GELU(),
            nn.Linear(model_dim // 2, 1),
        )

    def encode_visible(self, local_features, centers, radii):
        token = self.visible_point_encoder(local_features).amax(dim=2)
        return token + self.visible_position_encoder(torch.cat((centers, radii), dim=-1))

    def forward(
        self,
        visible_local_features,
        visible_centers,
        visible_radii,
        proposals,
        proposal_radii,
        known_free,
        visible_distance,
        noisy_centers,
        time,
        k,
    ):
        memory = self.encode_visible(
            visible_local_features, visible_centers, visible_radii
        )
        k_value = torch.as_tensor(
            k, device=proposals.device, dtype=proposals.dtype
        )
        if k_value.ndim == 0:
            k_value = k_value[None]
        k_value = (k_value / 8.0).reshape(-1, 1, 1).expand(
            -1, proposals.shape[1], -1
        )
        candidate_features = torch.cat(
            (
                proposals,
                noisy_centers,
                proposal_radii,
                known_free[..., None].to(proposals.dtype),
                visible_distance[..., None],
                k_value,
            ),
            dim=-1,
        )
        time_token = self.time_encoder(
            sinusoidal_time_embedding(time, self.model_dim)
        )[:, None]
        hidden = self.flow(
            self.candidate_encoder(candidate_features) + time_token,
            memory,
        )
        velocity = 0.35 * torch.tanh(self.velocity_head(hidden))
        log_radius_residual = 2.0 * torch.tanh(self.radius_head(hidden))
        existence_logits = self.existence_head(hidden)[..., 0]
        return {
            "velocity": velocity,
            "log_radius_residual": log_radius_residual,
            "existence_logits": existence_logits,
        }

    @torch.no_grad()
    def sample(
        self,
        visible_local_features,
        visible_centers,
        visible_radii,
        proposals,
        proposal_radii,
        known_free,
        visible_distance,
        k,
        steps: int = 8,
        noise_scale: float = 0.025,
        generator: torch.Generator | None = None,
    ):
        if generator is None:
            noise = torch.randn_like(proposals)
        else:
            noise = torch.randn(
                proposals.shape,
                device=proposals.device,
                dtype=proposals.dtype,
                generator=generator,
            )
        centers = proposals + float(noise_scale) * noise
        last = None
        for index in range(int(steps)):
            time = torch.full(
                (proposals.shape[0],),
                (index + 0.5) / steps,
                device=proposals.device,
                dtype=proposals.dtype,
            )
            last = self(
                visible_local_features,
                visible_centers,
                visible_radii,
                proposals,
                proposal_radii,
                known_free,
                visible_distance,
                centers,
                time,
                k,
            )
            centers = centers + last["velocity"] / steps
        radius = proposal_radii * torch.exp(last["log_radius_residual"])
        radius = radius.clamp(0.005, 0.45)
        existence = torch.sigmoid(last["existence_logits"])
        # Known-free space is a hard geometric exclusion, not a soft score.
        existence = existence * (~known_free).to(existence.dtype)
        return {
            "centers": centers,
            "radii": radius,
            "existence": existence,
            "existence_logits": last["existence_logits"],
        }

