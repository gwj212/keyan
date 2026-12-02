"""Small object-centred Gaussian completion head used by the P0 pilot.

This is intentionally a capacity/geometry feasibility module, not the final
diffusion model.  It consumes a permutation-invariant set of VGGT patch tokens
from the real condition views and emits only additional Gaussians.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ObjectFrame:
    centre: torch.Tensor
    radius: torch.Tensor
    base_scale: torch.Tensor
    axes: torch.Tensor | None = None
    extents: torch.Tensor | None = None


def fibonacci_sphere(count: int) -> torch.Tensor:
    index = torch.arange(count, dtype=torch.float32)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (index + 0.5) / count
    radius = torch.sqrt((1.0 - y.square()).clamp_min(0.0))
    theta = golden * index
    return torch.stack((radius * torch.cos(theta), y, radius * torch.sin(theta)), dim=-1)


def estimate_object_frame(
    prediction: dict,
    object_masks: torch.Tensor,
    valid_masks: torch.Tensor,
    condition_count: int,
    max_points: int = 32768,
) -> ObjectFrame:
    """Estimate an oracle foreground frame for the first feasibility gate.

    P0 deliberately uses training masks to test whether the representation has
    useful capacity.  A later gate must replace this with predicted foreground
    confidence before claiming a deployable method.
    """

    xyz = prediction["gaussians"]["xyz"][0, :condition_count].float()
    scale = prediction["gaussians"]["scale"][0, :condition_count].float()
    selector = (
        object_masks[:condition_count].flatten(1).to(xyz.device)
        & valid_masks[:condition_count].flatten(1).to(xyz.device)
    )
    points = xyz[selector]
    scales = scale[selector]
    if points.shape[0] < 64:
        opacity = prediction["gaussians"]["opacity"][0, :condition_count, :, 0].float()
        selector = valid_masks[:condition_count].flatten(1).to(xyz.device)
        threshold = torch.quantile(opacity[selector], 0.80)
        selector = selector & (opacity >= threshold)
        points = xyz[selector]
        scales = scale[selector]
    if points.shape[0] < 16:
        raise RuntimeError("insufficient observed points for an object frame")
    if points.shape[0] > max_points:
        stride = max(1, points.shape[0] // max_points)
        points = points[::stride][:max_points]
        scales = scales[::stride][:max_points]
    centre = points.median(dim=0).values
    distance = torch.linalg.vector_norm(points - centre, dim=-1)
    radius = torch.quantile(distance, 0.80).clamp_min(1e-3)
    base_scale = scales.median(dim=0).values.clamp_min(radius * 1e-4)
    return ObjectFrame(centre=centre, radius=radius, base_scale=base_scale)


def predicted_foreground_probability(
    prediction: dict,
    valid_masks: torch.Tensor,
    condition_count: int,
    foreground_quantile: float = 0.68,
) -> torch.Tensor:
    """Build soft foreground support using only VGGT-G predictions.

    The score combines Gaussian opacity, depth confidence, a weak central
    prior, and the known padding-validity mask. No ground-truth object mask is
    read. Object-centric training images make the central prior appropriate;
    it remains deliberately weak so off-centre evidence can survive.
    """

    opacity = prediction["gaussians"]["opacity"][0, :condition_count, :, 0].float().clone()
    height, width = (int(value) for value in valid_masks.shape[-2:])
    if height * width != opacity.shape[-1]:
        raise ValueError(
            "Gaussian opacity count does not match the input canvas: "
            f"{opacity.shape[-1]} != {height}x{width}"
        )
    opacity = opacity.reshape(condition_count, height, width)
    confidence = prediction["depth_conf"][0, :condition_count].float().clone()
    while confidence.ndim > 3 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    if confidence.shape[-2:] != (height, width):
        confidence = F.interpolate(
            confidence[:, None], (height, width), mode="bilinear", align_corners=False
        )[:, 0]
    valid = F.interpolate(
        valid_masks[:condition_count, None].float().to(opacity.device),
        (height, width), mode="nearest",
    )[:, 0] > 0.5

    def robust_unit(value: torch.Tensor) -> torch.Tensor:
        flat = value.flatten(1)
        low = torch.quantile(flat, 0.10, dim=1)[:, None, None]
        high = torch.quantile(flat, 0.90, dim=1)[:, None, None]
        return ((value - low) / (high - low).clamp_min(1e-6)).clamp(0.0, 1.0)

    opacity_score = robust_unit(opacity)
    confidence_score = robust_unit(torch.log1p(confidence.clamp_min(0.0)))
    coordinate_y = torch.linspace(-1.0, 1.0, height, device=opacity.device)
    coordinate_x = torch.linspace(-1.0, 1.0, width, device=opacity.device)
    yy, xx = torch.meshgrid(coordinate_y, coordinate_x, indexing="ij")
    central = torch.exp(-0.5 * (xx.square() + yy.square()) / 0.75**2)
    raw = opacity_score * (0.35 + 0.65 * confidence_score) * (0.65 + 0.35 * central)
    raw = raw * valid.float()
    thresholds = []
    for view in range(condition_count):
        values = raw[view][valid[view]]
        thresholds.append(
            torch.quantile(values, float(foreground_quantile))
            if values.numel()
            else raw.new_tensor(1.0)
        )
    threshold = torch.stack(thresholds)[:, None, None]
    soft = torch.sigmoid((raw - threshold) / 0.08) * valid.float()
    # Remove isolated high-confidence speckles without imposing a hard mask.
    soft = F.avg_pool2d(soft[:, None], 5, stride=1, padding=2)[:, 0]
    return soft.clamp(0.0, 1.0)


def estimate_anisotropic_frame(
    prediction: dict,
    foreground_probability: torch.Tensor,
    valid_masks: torch.Tensor,
    condition_count: int,
    max_points: int = 32768,
) -> ObjectFrame:
    """Estimate a robust PCA ellipsoid from predicted VGGT foreground points."""

    xyz = prediction["gaussians"]["xyz"][0, :condition_count].float().clone()
    scale = prediction["gaussians"]["scale"][0, :condition_count].float().clone()
    height, width = (int(value) for value in foreground_probability.shape[-2:])
    probability = foreground_probability.reshape(condition_count, -1).to(xyz.device)
    valid = F.interpolate(
        valid_masks[:condition_count, None].float().to(xyz.device),
        (height, width), mode="nearest",
    )[:, 0].reshape(condition_count, -1) > 0.5
    selector = valid & (probability >= 0.52)
    points = xyz[selector]
    scales = scale[selector]
    weights = probability[selector]
    if points.shape[0] < 128:
        eligible = probability.masked_fill(~valid, -1.0).flatten()
        keep = min(max(128, eligible.numel() // 20), eligible.numel())
        indices = torch.topk(eligible, keep).indices
        flat_xyz = xyz.reshape(-1, 3)
        flat_scale = scale.reshape(-1, 3)
        points, scales = flat_xyz[indices], flat_scale[indices]
        weights = eligible[indices].clamp_min(1e-3)
    if points.shape[0] > max_points:
        indices = torch.linspace(
            0, points.shape[0] - 1, max_points, device=points.device
        ).long()
        points, scales, weights = points[indices], scales[indices], weights[indices]

    centre = points.median(dim=0).values
    delta = points - centre
    distance = torch.linalg.vector_norm(delta, dim=-1)
    cutoff = torch.quantile(distance, 0.90)
    robust = distance <= cutoff
    delta = delta[robust]
    scales = scales[robust]
    weights = weights[robust]
    weights = weights / weights.sum().clamp_min(1e-6)
    covariance = (delta * weights[:, None]).transpose(0, 1) @ delta
    eigenvalues, axes = torch.linalg.eigh(covariance)
    order = torch.argsort(eigenvalues, descending=True)
    axes = axes[:, order]
    if torch.linalg.det(axes) < 0:
        axes[:, -1] = -axes[:, -1]
    local = delta @ axes
    extents = torch.quantile(local.abs(), 0.88, dim=0)
    extent_floor = torch.quantile(distance[robust], 0.50).clamp_min(1e-3) * 0.15
    extents = extents.clamp_min(extent_floor)
    radius = torch.linalg.vector_norm(extents).clamp_min(1e-3)
    base_scale = scales.median(dim=0).values.clamp_min(extents.min() * 1e-4)
    return ObjectFrame(
        centre=centre,
        radius=radius,
        base_scale=base_scale,
        axes=axes,
        extents=extents,
    )


class ObjectCompletionHead(nn.Module):
    """Decode VGGT geometry memory into a bounded 360-degree Gaussian set."""

    def __init__(
        self,
        token_dim: int = 2048,
        query_dim: int = 128,
        query_count: int = 512,
        memory_side: int = 8,
    ) -> None:
        super().__init__()
        self.query_count = int(query_count)
        self.memory_side = int(memory_side)
        self.memory_projection = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, query_dim),
        )
        self.queries = nn.Parameter(torch.randn(query_count, query_dim) * 0.02)
        self.context_projection = nn.Linear(query_dim, query_dim)
        self.attention = nn.MultiheadAttention(query_dim, 4, batch_first=True)
        self.norm = nn.LayerNorm(query_dim)
        self.decoder = nn.Sequential(
            nn.Linear(query_dim, query_dim),
            nn.GELU(),
            nn.Linear(query_dim, 15),
        )
        self.register_buffer("directions", fibonacci_sphere(query_count), persistent=True)
        nn.init.normal_(self.decoder[-1].weight, std=1e-4)
        nn.init.zeros_(self.decoder[-1].bias)
        with torch.no_grad():
            self.decoder[-1].bias[4:7] = 0.50
            self.decoder[-1].bias[11] = -2.50

    def _pool_memory(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B,K,P,D]. Mean aggregation over K remains valid for K>N
        # settings without changing any learned parameter shape.
        batch, views, patches, channels = tokens.shape
        side = int(round(math.sqrt(patches)))
        if side * side != patches:
            raise ValueError(f"patch count is not square: {patches}")
        value = tokens.float().reshape(batch * views, side, side, channels)
        value = value.permute(0, 3, 1, 2)
        value = F.adaptive_avg_pool2d(value, (self.memory_side, self.memory_side))
        value = value.flatten(2).transpose(1, 2)
        value = self.memory_projection(value)
        return value.reshape(batch, views * self.memory_side**2, -1)

    def forward(self, tokens: torch.Tensor, frame: ObjectFrame) -> dict[str, torch.Tensor]:
        if tokens.shape[0] != 1:
            raise ValueError("P0 currently supports batch size one")
        memory = self._pool_memory(tokens)
        context = self.context_projection(memory.mean(dim=1, keepdim=True))
        query = self.queries.unsqueeze(0) + context
        attended, _ = self.attention(query, memory, memory, need_weights=False)
        parameters = self.decoder(self.norm(query + attended))[0]

        radial = 0.65 + 0.45 * torch.sigmoid(parameters[:, 0:1])
        local = 0.25 * torch.tanh(parameters[:, 1:4])
        unit_offset = radial * self.directions + local
        if frame.axes is not None and frame.extents is not None:
            xyz = frame.centre[None] + (unit_offset * frame.extents[None]) @ frame.axes.T
        else:
            xyz = frame.centre[None] + frame.radius * unit_offset

        scale_multiplier = torch.exp(parameters[:, 4:7].clamp(-1.5, 1.5))
        scale = frame.base_scale[None] * scale_multiplier
        identity = parameters.new_tensor((1.0, 0.0, 0.0, 0.0))
        rotation = F.normalize(parameters[:, 7:11] + identity, dim=-1)
        opacity = 0.80 * torch.sigmoid(parameters[:, 11:12])
        color = torch.sigmoid(parameters[:, 12:15])
        return {
            "xyz": xyz,
            "rotation": rotation,
            "scale": scale,
            "opacity": opacity,
            "color": color,
        }


def append_completion(base: dict[str, torch.Tensor], completion: dict[str, torch.Tensor]):
    return {
        key: torch.cat((base[key].detach(), completion[key]), dim=0)
        for key in ("xyz", "rotation", "scale", "opacity", "color")
    }

