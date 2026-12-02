"""Image-conditioned Gaussian attributes and ownership for AdaPoinTr centres.

AdaPoinTr supplies object-surface proposals.  Frozen VGGT layer-23 patch
features are sampled at the projection of each proposal and are used together
with proposal geometry to decide whether the proposal is a real missing
surface and to decode its local Gaussian attributes.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class AdaPoinTrVGGTGaussianBridge(nn.Module):
    def __init__(
        self,
        token_dim: int = 2048,
        geometry_dim: int = 7,
        model_dim: int = 128,
        slots_per_candidate: int = 8,
        heads: int = 8,
        depth: int = 2,
        maximum_offset: float = 0.12,
        relative_scale: bool = False,
        maximum_log_scale_residual: float = 2.0,
        per_slot_occupancy: bool = False,
    ):
        super().__init__()
        self.slots_per_candidate = int(slots_per_candidate)
        self.maximum_offset = float(maximum_offset)
        self.relative_scale = bool(relative_scale)
        self.maximum_log_scale_residual = float(maximum_log_scale_residual)
        self.per_slot_occupancy = bool(per_slot_occupancy)
        self.image_encoder = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, model_dim * 2),
            nn.GELU(), nn.Linear(model_dim * 2, model_dim),
        )
        self.global_encoder = nn.Sequential(
            nn.LayerNorm(token_dim), nn.Linear(token_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.geometry_encoder = nn.Sequential(
            nn.Linear(geometry_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim, nhead=heads, dim_feedforward=model_dim * 4,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.context = nn.TransformerEncoder(
            layer, num_layers=depth, norm=nn.LayerNorm(model_dim)
        )
        self.ownership_head = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim), nn.GELU(),
            nn.Linear(model_dim, 1),
        )
        self.slot_embeddings = nn.Parameter(
            torch.randn(1, 1, slots_per_candidate, model_dim) * model_dim**-0.5
        )
        self.slot_trunk = nn.Sequential(
            nn.LayerNorm(model_dim), nn.Linear(model_dim, model_dim * 2), nn.GELU(),
            nn.Linear(model_dim * 2, model_dim), nn.GELU(),
        )
        self.geometry_head = nn.Linear(model_dim, 3)
        self.attribute_head = nn.Linear(model_dim, 11)
        self.slot_occupancy_head = nn.Linear(model_dim, 1)

    def forward(
        self,
        candidate_xyz_normalized: torch.Tensor,
        projected_patch_features: torch.Tensor,
        global_patch_feature: torch.Tensor,
        geometry_features: torch.Tensor,
        scale_anchor: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        token = (
            self.image_encoder(projected_patch_features)
            + self.geometry_encoder(geometry_features)
            + self.global_encoder(global_patch_feature)[:, None]
        )
        token = self.context(token)
        ownership_logits = self.ownership_head(token).squeeze(-1)
        slots = self.slot_trunk(token[:, :, None] + self.slot_embeddings)
        offset = self.maximum_offset * torch.tanh(self.geometry_head(slots))
        xyz = candidate_xyz_normalized[:, :, None] + offset
        attributes = self.attribute_head(slots)
        if self.relative_scale:
            if scale_anchor is None:
                raise ValueError("relative scale decoding requires scale_anchor")
            residual = self.maximum_log_scale_residual * torch.tanh(attributes[..., :3])
            log_scale = scale_anchor[:, :, None, :] + residual
        else:
            log_scale = -10.0 + 9.0 * torch.sigmoid(attributes[..., :3])
        opacity = torch.sigmoid(attributes[..., 3:4])
        rgb = torch.sigmoid(attributes[..., 4:7])
        identity = attributes.new_tensor((1.0, 0.0, 0.0, 0.0))
        quaternion = F.normalize(attributes[..., 7:11] + identity, dim=-1, eps=1e-6)
        slot_occupancy_logits = self.slot_occupancy_head(slots).squeeze(-1)

        def flatten(value: torch.Tensor) -> torch.Tensor:
            return value.reshape(value.shape[0], -1, value.shape[-1])

        return {
            "ownership_logits": ownership_logits,
            "slot_occupancy_logits": slot_occupancy_logits,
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
        }


def select_groups(prediction: dict[str, torch.Tensor], mask: torch.Tensor):
    result = {
        "ownership_logits": prediction["ownership_logits"][:, mask],
        "slot_occupancy_logits": prediction["slot_occupancy_logits"][:, mask],
    }
    for name in ("xyz", "log_scale", "opacity", "rgb", "quaternion"):
        grouped = prediction[f"{name}_grouped"][:, mask]
        result[f"{name}_grouped"] = grouped
        result[name] = grouped.reshape(grouped.shape[0], -1, grouped.shape[-1])
    return result


def world_completion(
    prediction: dict[str, torch.Tensor],
    centre: torch.Tensor,
    radius: torch.Tensor,
) -> dict[str, torch.Tensor]:
    probability = torch.sigmoid(prediction["ownership_logits"])[..., None, None]
    if "slot_occupancy_logits" in prediction:
        slot_probability = torch.sigmoid(
            prediction["slot_occupancy_logits"]
        )[..., None]
    else:
        slot_probability = torch.ones_like(prediction["opacity_grouped"])
    xyz = prediction["xyz_grouped"][0] * radius + centre
    scale = torch.exp(prediction["log_scale_grouped"][0]) * radius
    opacity = prediction["opacity_grouped"][0] * probability[0] * slot_probability[0]
    return {
        "xyz": xyz.reshape(-1, 3),
        "rotation": prediction["quaternion_grouped"][0].reshape(-1, 4),
        "scale": scale.reshape(-1, 3).clamp_min(1e-6),
        "opacity": opacity.reshape(-1, 1).clamp(0.0, 0.99),
        "color": prediction["rgb_grouped"][0].reshape(-1, 3).clamp(0.0, 1.0),
    }
