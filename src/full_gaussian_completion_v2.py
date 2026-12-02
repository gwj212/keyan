"""Stage-A primitives for unified full-scene Gaussian completion.

VGGT supplies visible evidence, while visible and generated surface tokens are
decoded by one shared attribute head.  This module deliberately does not use the
old additive v4 bridge as its representation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


SPLIT_COUNTS = (0, 1, 2, 4, 8)


def _normalise_quaternion(value: torch.Tensor) -> torch.Tensor:
    fallback = torch.zeros_like(value)
    fallback[..., 0] = 1.0
    norm = torch.linalg.vector_norm(value, dim=-1, keepdim=True)
    return torch.where(norm > 1e-8, value / norm.clamp_min(1e-8), fallback)


def _logit(value: torch.Tensor) -> torch.Tensor:
    value = value.clamp(1e-5, 1.0 - 1e-5)
    return torch.log(value) - torch.log1p(-value)


def transform_points(points: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    if points.ndim != 3 or matrix.shape != (points.shape[0], 4, 4):
        raise ValueError("points must be [B,N,3] and matrix must be [B,4,4]")
    homogeneous = torch.cat((points, torch.ones_like(points[..., :1])), dim=-1)
    return torch.matmul(homogeneous, matrix.transpose(-1, -2))[..., :3]


def invert_rigid(matrix: torch.Tensor) -> torch.Tensor:
    rotation = matrix[:, :3, :3]
    translation = matrix[:, :3, 3]
    result = torch.eye(4, device=matrix.device, dtype=matrix.dtype)[None].repeat(
        matrix.shape[0], 1, 1
    )
    result[:, :3, :3] = rotation.transpose(-1, -2)
    result[:, :3, 3] = -torch.matmul(
        rotation.transpose(-1, -2), translation[..., None]
    )[..., 0]
    return result


def _weighted_quantile(
    values: torch.Tensor, weights: torch.Tensor, quantile: float
) -> torch.Tensor:
    order = values.argsort(dim=-1)
    sorted_values = values.gather(-1, order)
    sorted_weights = weights.gather(-1, order).clamp_min(0.0)
    cumulative = sorted_weights.cumsum(dim=-1)
    threshold = quantile * cumulative[:, -1:].clamp_min(1e-8)
    index = (cumulative < threshold).sum(dim=-1).clamp_max(values.shape[-1] - 1)
    return sorted_values.gather(-1, index[:, None])


@dataclass
class VisibleSim3Frame:
    world_to_reference: torch.Tensor
    reference_to_world: torch.Tensor
    centre: torch.Tensor
    radius: torch.Tensor

    def canonicalise_xyz(self, world_xyz: torch.Tensor) -> torch.Tensor:
        reference = transform_points(world_xyz, self.world_to_reference)
        return (reference - self.centre[:, None]) / self.radius[:, None]

    def decanonicalise_xyz(self, canonical_xyz: torch.Tensor) -> torch.Tensor:
        reference = canonical_xyz * self.radius[:, None] + self.centre[:, None]
        return transform_points(reference, self.reference_to_world)

    def canonicalise_scale(self, world_scale: torch.Tensor) -> torch.Tensor:
        return world_scale / self.radius[:, None]

    def decanonicalise_scale(self, canonical_scale: torch.Tensor) -> torch.Tensor:
        return canonical_scale * self.radius[:, None]


def build_visible_sim3_frame(
    world_xyz: torch.Tensor,
    world_to_first_camera: torch.Tensor,
    opacity: torch.Tensor,
    confidence: torch.Tensor | None = None,
    valid: torch.Tensor | None = None,
    radius_quantile: float = 0.95,
) -> VisibleSim3Frame:
    """Use only currently visible points to build the shared Teacher/VGGT frame."""
    if confidence is None:
        confidence = torch.ones_like(opacity)
    if valid is None:
        valid = torch.ones_like(opacity, dtype=torch.bool)
    reference_xyz = transform_points(world_xyz, world_to_first_camera)
    weights = opacity.squeeze(-1).clamp_min(0.0)
    weights = weights * confidence.squeeze(-1).clamp_min(0.0)
    weights = weights * valid.squeeze(-1).to(weights.dtype)
    empty = weights.sum(dim=-1, keepdim=True) <= 1e-8
    weights = torch.where(empty, valid.squeeze(-1).to(weights.dtype), weights)
    weights = torch.where(
        weights.sum(dim=-1, keepdim=True) <= 1e-8,
        torch.ones_like(weights), weights,
    )
    centre = (reference_xyz * weights[..., None]).sum(dim=1)
    centre = centre / weights.sum(dim=1, keepdim=True).clamp_min(1e-8)
    distance = torch.linalg.vector_norm(reference_xyz - centre[:, None], dim=-1)
    radius = _weighted_quantile(distance, weights, radius_quantile).clamp_min(1e-4)
    return VisibleSim3Frame(
        world_to_reference=world_to_first_camera,
        reference_to_world=invert_rigid(world_to_first_camera),
        centre=centre,
        radius=radius,
    )


def canonicalise_camera_extrinsics(
    world_to_camera: torch.Tensor, frame: VisibleSim3Frame
) -> torch.Tensor:
    """Express calibrated cameras in the visible-surface canonical frame.

    ``world_to_camera`` is ``[B,V,3,4]``.  Projection is invariant to the
    uniform division by ``frame.radius``, so the returned matrices are rigid
    world-to-camera transforms for canonical points.
    """
    if world_to_camera.ndim != 4 or world_to_camera.shape[-2:] != (3, 4):
        raise ValueError("world_to_camera must have shape [B,V,3,4]")
    if world_to_camera.shape[0] != frame.world_to_reference.shape[0]:
        raise ValueError("camera batch does not match canonical-frame batch")
    first_rotation = frame.world_to_reference[:, :3, :3]
    first_translation = frame.world_to_reference[:, :3, 3]
    target_rotation = world_to_camera[..., :3]
    target_translation = world_to_camera[..., 3]
    relative_rotation = torch.matmul(
        target_rotation, first_rotation.transpose(-1, -2)[:, None]
    )
    reference_offset = frame.centre - first_translation
    relative_translation = torch.matmul(
        relative_rotation, reference_offset[:, None, :, None]
    )[..., 0]
    radius = frame.radius.reshape(frame.radius.shape[0], 1, 1)
    relative_translation = (
        relative_translation + target_translation
    ) / radius
    return torch.cat((relative_rotation, relative_translation[..., None]), dim=-1)


def canonicalise_gaussians(gaussians, frame: VisibleSim3Frame):
    result = dict(gaussians)
    result["xyz"] = frame.canonicalise_xyz(gaussians["xyz"])
    result["scale"] = frame.canonicalise_scale(gaussians["scale"])
    return result


def decanonicalise_gaussians(gaussians, frame: VisibleSim3Frame):
    result = dict(gaussians)
    result["xyz"] = frame.decanonicalise_xyz(gaussians["xyz"])
    result["scale"] = frame.decanonicalise_scale(gaussians["scale"])
    return result


def fibonacci_sphere(count: int, device=None, dtype=None) -> torch.Tensor:
    index = torch.arange(count, device=device, dtype=dtype)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - 2.0 * (index + 0.5) / count
    radial = torch.sqrt((1.0 - y.square()).clamp_min(0.0))
    angle = golden * index
    return torch.stack((radial * torch.cos(angle), y, radial * torch.sin(angle)), dim=-1)


def gaussian_evidence_features(
    visible,
    confidence: torch.Tensor,
    foreground_probability: torch.Tensor,
    observation_fraction: torch.Tensor,
    input_fraction: torch.Tensor,
) -> torch.Tensor:
    """Create the common 18-D visible evidence contract."""
    return torch.cat(
        (
            visible["xyz"], torch.log(visible["scale"].clamp_min(1e-6)),
            visible["opacity"], visible["color"], visible["rotation"],
            confidence, foreground_probability, observation_fraction,
            input_fraction,
        ), dim=-1,
    )


class CompleteShapeQueryGenerator(nn.Module):
    def __init__(
        self, evidence_dim, image_dim, hidden_dim, query_count, heads, depth,
        radial_layers=(0.40, 0.70, 1.00, 1.30),
    ):
        super().__init__()
        self.query_count = int(query_count)
        if self.query_count % len(radial_layers) != 0:
            raise ValueError("query_count must be divisible by radial layer count")
        self.evidence_projection = nn.Sequential(
            nn.LayerNorm(evidence_dim), nn.Linear(evidence_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, hidden_dim),
        )
        self.image_projection = nn.Sequential(
            nn.LayerNorm(image_dim), nn.Linear(image_dim, hidden_dim)
        )
        self.image_gate_logit = nn.Parameter(torch.tensor(-0.5))
        self.query_embedding = nn.Parameter(torch.randn(query_count, hidden_dim) * 0.02)
        direction_count = self.query_count // len(radial_layers)
        directions = fibonacci_sphere(direction_count, dtype=torch.float32)
        anchors = torch.cat(
            [directions * float(radius) for radius in radial_layers], dim=0
        )
        self.register_buffer(
            "query_anchors", anchors
        )
        self.k_projection = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        layer = nn.TransformerDecoderLayer(
            hidden_dim, heads, dim_feedforward=4 * hidden_dim,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.flow = nn.TransformerDecoder(
            layer, depth, norm=nn.LayerNorm(hidden_dim)
        )
        self.anchor_projection = nn.Sequential(
            nn.Linear(3, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, hidden_dim)
        )
        self.velocity_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(), nn.Linear(hidden_dim, 3),
        )
        self.existence_head = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(), nn.Linear(hidden_dim // 2, 1),
        )

    def forward(self, evidence, image_evidence):
        memory = self.evidence_projection(evidence.float())
        image_memory = self.image_projection(image_evidence.float())
        memory = memory + torch.sigmoid(self.image_gate_logit) * image_memory
        anchors = self.query_anchors.to(memory)[None].expand(memory.shape[0], -1, -1)
        query = self.query_embedding.to(memory)[None].expand(memory.shape[0], -1, -1)
        k_fraction = evidence[..., -1:].mean(dim=1, keepdim=True)
        query = (
            query + self.anchor_projection(anchors)
            + self.k_projection(k_fraction)
        )
        token = self.flow(query, memory)
        coarse_xyz = anchors + 0.45 * torch.tanh(self.velocity_head(token))
        existence_logits = self.existence_head(token)[..., 0]
        return token, coarse_xyz, memory, existence_logits


class UnifiedFullGaussianModel(nn.Module):
    """One token set and one attribute head for all final Gaussians."""

    def __init__(
        self, evidence_dim=18, image_dim=2048, hidden_dim=192, query_count=4096,
        heads=8, depth=4, maximum_children=8,
        visible_xyz_limit=0.02, hidden_xyz_limit=0.18,
    ):
        super().__init__()
        if maximum_children != 8:
            raise ValueError("the split contract requires eight child slots")
        self.maximum_children = maximum_children
        self.visible_xyz_limit = float(visible_xyz_limit)
        self.hidden_xyz_limit = float(hidden_xyz_limit)
        self.generator = CompleteShapeQueryGenerator(
            evidence_dim, image_dim, hidden_dim, query_count, heads, depth
        )
        self.visible_projection = nn.Sequential(
            nn.LayerNorm(evidence_dim), nn.Linear(evidence_dim, hidden_dim)
        )
        self.visible_image_projection = nn.Sequential(
            nn.LayerNorm(image_dim), nn.Linear(image_dim, hidden_dim)
        )
        self.role_embedding = nn.Embedding(2, hidden_dim)
        self.child_embedding = nn.Embedding(maximum_children, hidden_dim)
        layer = nn.TransformerEncoderLayer(
            hidden_dim, heads, dim_feedforward=4 * hidden_dim,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.joint_decoder = nn.TransformerEncoder(layer, max(1, depth // 2))
        self.attribute_trunk = nn.Sequential(
            nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, hidden_dim), nn.GELU()
        )
        self.shared_attribute_head = nn.Linear(hidden_dim, 14)
        self.existence_head = nn.Linear(hidden_dim, 1)
        self.split_head = nn.Linear(hidden_dim, len(SPLIT_COUNTS))
        self.k_controller = nn.Sequential(
            nn.Linear(1, hidden_dim), nn.GELU(),
            nn.Linear(hidden_dim, 1 + len(SPLIT_COUNTS)),
        )
        nn.init.zeros_(self.shared_attribute_head.weight)
        nn.init.zeros_(self.shared_attribute_head.bias)
        nn.init.constant_(self.existence_head.bias, 1.0)
        nn.init.zeros_(self.split_head.weight)
        nn.init.zeros_(self.split_head.bias)
        with torch.no_grad():
            self.split_head.bias[3] = 1.0

    def _activity(self, existence_logits, split_logits, hard):
        counts = torch.tensor(SPLIT_COUNTS, device=split_logits.device)
        if hard:
            split_index = split_logits.argmax(dim=-1)
            selected = counts[split_index]
            slot = torch.arange(self.maximum_children, device=split_logits.device)
            occupancy = (slot[None, None] < selected[..., None]).to(split_logits.dtype)
            existence = (existence_logits.sigmoid() >= 0.5).to(split_logits.dtype)
        else:
            probability = split_logits.softmax(dim=-1)
            slot = torch.arange(self.maximum_children, device=split_logits.device)
            masks = (slot[None, :] < counts[:, None]).to(split_logits.dtype)
            occupancy = torch.einsum("bqk,ks->bqs", probability, masks)
            selected = torch.einsum("bqk,k->bq", probability, counts.to(probability.dtype))
            existence = existence_logits.sigmoid()
        return occupancy * existence[..., None], selected

    def forward(self, visible, evidence, image_evidence, hard_split=None):
        if hard_split is None:
            hard_split = not self.training
        batch, visible_count = visible["xyz"].shape[:2]
        query_token, coarse_xyz, memory, prior_existence = self.generator(
            evidence, image_evidence
        )
        visible_token = (
            self.visible_projection(evidence.float())
            + torch.sigmoid(self.generator.image_gate_logit)
            * self.visible_image_projection(image_evidence.float())
        )
        combined = torch.cat(
            (visible_token + self.role_embedding.weight[0],
             query_token + self.role_embedding.weight[1]), dim=1,
        )
        combined = self.joint_decoder(combined)
        visible_token, query_token = combined[:, :visible_count], combined[:, visible_count:]
        visible_slot = visible_token + self.child_embedding.weight[0]
        child_token = query_token[:, :, None] + self.child_embedding.weight[None, None]
        # Visible tokens have one protected slot while complete-shape queries
        # have eight adaptive child slots.  Apply the exact same trunk/head to
        # both without padding the visible branch to eight redundant copies.
        visible_raw = self.shared_attribute_head(self.attribute_trunk(visible_slot))
        child_raw = self.shared_attribute_head(self.attribute_trunk(child_token))

        visible_xyz = visible["xyz"] + self.visible_xyz_limit * torch.tanh(visible_raw[..., :3])
        visible_scale = visible["scale"] * torch.exp(0.10 * torch.tanh(visible_raw[..., 3:6]))
        visible_rotation = _normalise_quaternion(
            visible["rotation"] + 0.10 * torch.tanh(visible_raw[..., 6:10])
        )
        visible_opacity = torch.sigmoid(
            _logit(visible["opacity"]) + 0.50 * torch.tanh(visible_raw[..., 10:11])
        )
        visible_color = (visible["color"] + 0.10 * torch.tanh(visible_raw[..., 11:14])).clamp(0, 1)

        child_xyz = coarse_xyz[:, :, None] + self.hidden_xyz_limit * torch.tanh(child_raw[..., :3])
        child_scale = torch.exp(-4.0 + 1.5 * torch.tanh(child_raw[..., 3:6]))
        identity = torch.zeros_like(child_raw[..., 6:10]); identity[..., 0] = 1.0
        child_rotation = _normalise_quaternion(identity + 0.25 * torch.tanh(child_raw[..., 6:10]))
        child_opacity = torch.sigmoid(0.5 + 2.0 * torch.tanh(child_raw[..., 10:11]))
        child_color = torch.sigmoid(child_raw[..., 11:14])
        k_fraction = evidence[..., -1:].mean(dim=1)
        controller = self.k_controller(k_fraction)
        existence_logits = (
            prior_existence + self.existence_head(query_token)[..., 0]
            + controller[:, None, 0]
        )
        split_logits = self.split_head(query_token) + controller[:, None, 1:]
        activity, selected_count = self._activity(existence_logits, split_logits, bool(hard_split))
        child_opacity = child_opacity * activity[..., None]

        def flatten(value):
            return value.reshape(batch, -1, value.shape[-1])

        return {
            "xyz": torch.cat((visible_xyz, flatten(child_xyz)), dim=1),
            "scale": torch.cat((visible_scale, flatten(child_scale)), dim=1),
            "rotation": torch.cat((visible_rotation, flatten(child_rotation)), dim=1),
            "opacity": torch.cat((visible_opacity, flatten(child_opacity)), dim=1),
            "color": torch.cat((visible_color, flatten(child_color)), dim=1),
            "activity": activity, "existence_logits": existence_logits,
            "split_logits": split_logits, "selected_count": selected_count,
            "coarse_xyz": coarse_xyz, "memory": memory,
            "image_gate": torch.sigmoid(self.generator.image_gate_logit),
            "raw_visible_attributes": visible_raw,
            "raw_child_attributes": child_raw,
            "visible_count": torch.tensor(visible_count, device=visible_xyz.device),
        }


def bounded_visible_residual_loss(prediction, visible):
    count = int(prediction["visible_count"])
    return sum(
        F.smooth_l1_loss(prediction[key][:, :count], visible[key])
        for key in ("xyz", "scale", "opacity", "color")
    )


def weighted_surface_chamfer(prediction, target_xyz):
    count = int(prediction["visible_count"])
    predicted_xyz = prediction["xyz"][:, count:]
    predicted_weight = prediction["opacity"][:, count:, 0].clamp_min(1e-5)
    distance = torch.cdist(predicted_xyz.float(), target_xyz.float())
    precision = (distance.amin(dim=-1) * predicted_weight).sum(dim=-1)
    precision = precision / predicted_weight.sum(dim=-1).clamp_min(1e-5)
    coverage = distance.amin(dim=1).mean(dim=-1)
    return (precision + coverage).mean()


def surface_geometry_losses(prediction, target_xyz, visible_xyz, threshold=0.05):
    """Risk-targeted hidden-surface losses for the unified completion branch."""
    count = int(prediction["visible_count"])
    predicted_xyz = prediction["xyz"][:, count:].float()
    predicted_weight = prediction["opacity"][:, count:, 0].float().clamp_min(1e-6)
    distance = torch.cdist(predicted_xyz, target_xyz.float())
    precision_distance = distance.amin(dim=-1)
    coverage_distance = distance.amin(dim=1)
    precision = (
        precision_distance * predicted_weight
    ).sum(dim=-1) / predicted_weight.sum(dim=-1).clamp_min(1e-6)
    coverage = coverage_distance.mean(dim=-1)
    worst_count = max(1, int(target_xyz.shape[1] * 0.10))
    coverage_p95 = coverage_distance.topk(worst_count, dim=-1).values.mean(dim=-1)
    precision_hit = torch.sigmoid((threshold - precision_distance) / 0.01)
    precision_hit = (
        precision_hit * predicted_weight
    ).sum(dim=-1) / predicted_weight.sum(dim=-1).clamp_min(1e-6)
    coverage_hit = torch.sigmoid((threshold - coverage_distance) / 0.01).mean(dim=-1)
    fscore = 2.0 * precision_hit * coverage_hit / (
        precision_hit + coverage_hit
    ).clamp_min(1e-6)
    visible_distance = torch.cdist(predicted_xyz, visible_xyz.float()).amin(dim=-1)
    visible_overlap = (
        F.relu(0.025 - visible_distance) * predicted_weight
    ).sum(dim=-1) / predicted_weight.sum(dim=-1).clamp_min(1e-6)
    loss = (
        precision + 2.0 * coverage + 0.75 * coverage_p95
        + 0.50 * (1.0 - fscore) + 2.0 * visible_overlap
    ).mean()
    return loss, {
        "precision": precision.mean(),
        "coverage": coverage.mean(),
        "coverage_p95": coverage_p95.mean(),
        "fscore_005": fscore.mean(),
        "visible_overlap": visible_overlap.mean(),
    }


def load_teacher_n1_initialization(model, checkpoint):
    """Warm-start matching Transformer/flow blocks from the accepted Teacher N1."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    source = payload.get("model", payload)
    target = model.state_dict()
    copied = []
    for source_prefix, target_prefix in (
        ("flow.", "generator.flow."),
        ("velocity_head.", "generator.velocity_head."),
        ("existence_head.", "generator.existence_head."),
    ):
        for name, value in source.items():
            if not name.startswith(source_prefix):
                continue
            mapped = target_prefix + name[len(source_prefix):]
            if mapped in target and target[mapped].shape == value.shape:
                target[mapped] = value
                copied.append(mapped)
    # N1 encodes 14 Teacher-visible attributes.  Copy those columns into the
    # shared 18-D evidence encoder and leave confidence/K columns initialized.
    first = "generator.evidence_projection.1.weight"
    if first in target and "visible_point_encoder.0.weight" in source:
        value = source["visible_point_encoder.0.weight"]
        if target[first].shape[0] == value.shape[0]:
            target[first][:, : value.shape[1]] = value
            copied.append(first)
    for src, dst in (
        ("visible_point_encoder.0.bias", "generator.evidence_projection.1.bias"),
        ("visible_point_encoder.2.weight", "generator.evidence_projection.3.weight"),
        ("visible_point_encoder.2.bias", "generator.evidence_projection.3.bias"),
    ):
        if src in source and dst in target and source[src].shape == target[dst].shape:
            target[dst] = source[src]
            copied.append(dst)
    model.load_state_dict(target)
    return copied
