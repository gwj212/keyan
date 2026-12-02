"""VGGT-conditioned surface-token flow and Gaussian decoder bridge.

The module keeps the N1 rectified-flow parameter names intact so that the
Teacher-only prior can be loaded directly.  New image projections are added
as residual conditioning.  The Gaussian attribute decoder remains a single
decoder for the refined completion candidates.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from adapointr_vggt_gaussian_bridge import AdaPoinTrVGGTGaussianBridge
from surface_token_rectified_flow import (
    SurfaceTokenRectifiedFlow,
    sinusoidal_time_embedding,
)


class ImageConditionedSurfaceTokenRectifiedFlow(SurfaceTokenRectifiedFlow):
    def __init__(self, token_dim: int = 2048, **kwargs):
        super().__init__(**kwargs)
        model_dim = self.model_dim
        self.candidate_image_encoder = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, model_dim * 2),
            nn.GELU(),
            nn.Linear(model_dim * 2, model_dim),
        )
        self.visible_image_encoder = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        self.global_image_encoder = nn.Sequential(
            nn.LayerNorm(token_dim),
            nn.Linear(token_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, model_dim),
        )
        # Start close to the accepted Teacher-only prior.  The image branch is
        # introduced smoothly instead of replacing its learned geometry.
        self.image_gate_logit = nn.Parameter(torch.tensor(-2.0))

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
        candidate_image_features,
        visible_image_features,
        global_image_feature,
    ):
        gate = torch.sigmoid(self.image_gate_logit)
        global_token = self.global_image_encoder(global_image_feature)[:, None]
        memory = self.encode_visible(
            visible_local_features, visible_centers, visible_radii
        )
        memory = memory + gate * (
            self.visible_image_encoder(visible_image_features) + global_token
        )
        k_value = torch.as_tensor(
            k, device=proposals.device, dtype=proposals.dtype
        )
        if k_value.ndim == 0:
            k_value = k_value[None]
        k_value = (k_value / 8.0).reshape(-1, 1, 1).expand(
            -1, proposals.shape[1], -1
        )
        candidate_features = torch.cat((
            proposals,
            noisy_centers,
            proposal_radii,
            known_free[..., None].to(proposals.dtype),
            visible_distance[..., None],
            k_value,
        ), dim=-1)
        time_token = self.time_encoder(
            sinusoidal_time_embedding(time, self.model_dim)
        )[:, None]
        query = self.candidate_encoder(candidate_features) + time_token
        query = query + gate * (
            self.candidate_image_encoder(candidate_image_features) + global_token
        )
        hidden = self.flow(query, memory)
        return {
            "velocity": 0.35 * torch.tanh(self.velocity_head(hidden)),
            "log_radius_residual": 2.0 * torch.tanh(self.radius_head(hidden)),
            "existence_logits": self.existence_head(hidden)[..., 0],
        }

    @torch.no_grad()
    def sample_conditioned(
        self,
        visible_local_features,
        visible_centers,
        visible_radii,
        proposals,
        proposal_radii,
        known_free,
        visible_distance,
        k,
        candidate_image_features,
        visible_image_features,
        global_image_feature,
        steps: int = 8,
        noise_scale: float = 0.025,
    ):
        centers = proposals + float(noise_scale) * torch.randn_like(proposals)
        last = None
        for index in range(int(steps)):
            time = torch.full(
                (proposals.shape[0],),
                (index + 0.5) / steps,
                device=proposals.device,
                dtype=proposals.dtype,
            )
            last = self(
                visible_local_features, visible_centers, visible_radii,
                proposals, proposal_radii, known_free, visible_distance,
                centers, time, k, candidate_image_features,
                visible_image_features, global_image_feature,
            )
            centers = centers + last["velocity"] / steps
        radii = proposal_radii * torch.exp(last["log_radius_residual"])
        radii = radii.clamp(0.005, 0.45)
        logits = last["existence_logits"].masked_fill(known_free, -20.0)
        return centers, radii, logits


def _surface_context(geometry: torch.Tensor, patch: torch.Tensor, count: int, slots: int):
    """Build local visible charts from nearest-visible VGGT features.

    geometry[..., 7:] stores the nearest visible canonical Gaussian feature:
    xyz, log-scale, opacity, RGB and normal.  Repeated nearest neighbours are
    harmless; spatial farthest sampling is approximated deterministically by
    sorting a mixed xyz key before selecting context centres.
    """
    visible = geometry[..., 7:20]
    xyz = visible[..., :3]
    key = xyz[..., 0] + 1.371 * xyz[..., 1] + 1.947 * xyz[..., 2]
    order = torch.argsort(key, dim=1)
    position = torch.linspace(
        0, max(order.shape[1] - 1, 0), count,
        device=order.device,
    ).round().long()
    centre_index = order[:, position]
    batch = torch.arange(xyz.shape[0], device=xyz.device)[:, None]
    centers = xyz[batch, centre_index]
    distance = torch.cdist(centers.float(), xyz.float()).to(xyz.dtype)
    neighbour = distance.topk(min(slots, xyz.shape[1]), largest=False).indices
    if neighbour.shape[-1] < slots:
        repeat = (slots + neighbour.shape[-1] - 1) // neighbour.shape[-1]
        neighbour = neighbour.repeat(1, 1, repeat)[..., :slots]
    batch_group = batch[:, :, None].expand_as(neighbour)
    members = visible[batch_group, neighbour]
    local_distance = torch.linalg.vector_norm(
        members[..., :3] - centers[:, :, None], dim=-1
    )
    radii = torch.quantile(local_distance.float(), 0.90, dim=-1, keepdim=True)
    radii = radii.to(xyz.dtype).clamp(0.015, 0.45)
    local_xyz = (members[..., :3] - centers[:, :, None]) / radii[..., None]
    # N1 used quaternion attributes (4D); real VGGT context exposes a stable
    # surface normal (3D).  The final zero channel keeps the 14D interface and
    # is learned away during joint adaptation.
    local = torch.cat((local_xyz, members[..., 3:], torch.zeros_like(local_xyz[..., :1])), dim=-1)
    visible_patch = patch[batch, centre_index]
    return local, centers, radii, visible_patch


class VGGTConditionedSurfaceGaussianBridge(nn.Module):
    def __init__(
        self,
        geometry_dim: int,
        model_dim: int,
        heads: int,
        depth: int,
        slots_per_candidate: int,
        maximum_offset: float,
        context_count: int = 256,
        context_slots: int = 8,
        flow_steps: int = 6,
        flow_noise_scale: float = 0.015,
    ):
        super().__init__()
        self.context_count = int(context_count)
        self.context_slots = int(context_slots)
        self.flow_steps = int(flow_steps)
        self.flow_noise_scale = float(flow_noise_scale)
        self.flow_prior = ImageConditionedSurfaceTokenRectifiedFlow(
            model_dim=model_dim, heads=heads, depth=depth,
        )
        self.decoder = AdaPoinTrVGGTGaussianBridge(
            geometry_dim=geometry_dim,
            model_dim=128,
            slots_per_candidate=slots_per_candidate,
            heads=8,
            depth=2,
            maximum_offset=maximum_offset,
            relative_scale=True,
            maximum_log_scale_residual=4.0,
            per_slot_occupancy=True,
        )
        self.decoder_ownership_scale = nn.Parameter(torch.tensor(-1.0))

    def forward(
        self,
        candidate_xyz_normalized,
        projected_patch_features,
        global_patch_feature,
        geometry_features,
        scale_anchor=None,
    ):
        local, visible_centers, visible_radii, visible_patch = _surface_context(
            geometry_features, projected_patch_features,
            self.context_count, self.context_slots,
        )
        proposal_radii = torch.exp(scale_anchor).amax(dim=-1, keepdim=True)
        proposal_radii = (2.0 * proposal_radii).clamp(0.01, 0.25)
        visible_distance = geometry_features[..., 3]
        # Projection fraction zero means unobserved, not known-free.  The
        # supervised existence loss remains responsible for rejecting it.
        known_free = torch.zeros_like(visible_distance, dtype=torch.bool)
        k = torch.round(geometry_features[:, 0, 6] * 8.0).clamp(1, 8)
        if self.training:
            time = torch.rand(
                candidate_xyz_normalized.shape[0],
                device=candidate_xyz_normalized.device,
                dtype=candidate_xyz_normalized.dtype,
            ).clamp(0.05, 0.95)
            noisy = candidate_xyz_normalized + self.flow_noise_scale * torch.randn_like(
                candidate_xyz_normalized
            )
            flow = self.flow_prior(
                local, visible_centers, visible_radii,
                candidate_xyz_normalized, proposal_radii, known_free,
                visible_distance, noisy, time, k,
                projected_patch_features, visible_patch, global_patch_feature,
            )
            refined = noisy + (1.0 - time[:, None, None]) * flow["velocity"]
            flow_logits = flow["existence_logits"]
            refined_radii = proposal_radii * torch.exp(flow["log_radius_residual"])
        else:
            refined, refined_radii, flow_logits = self.flow_prior.sample_conditioned(
                local, visible_centers, visible_radii,
                candidate_xyz_normalized, proposal_radii, known_free,
                visible_distance, k, projected_patch_features, visible_patch,
                global_patch_feature, steps=self.flow_steps,
                noise_scale=self.flow_noise_scale,
            )
            # Accepted N2.4 safety policy: sufficiently observed K8 inputs do
            # not receive hallucinated completion Gaussians.
            k8 = k >= 8
            flow_logits = torch.where(
                k8[:, None], torch.full_like(flow_logits, -20.0), flow_logits
            )
        updated_geometry = geometry_features.clone()
        updated_geometry[..., :3] = refined
        updated_geometry[..., 4:5] = torch.linalg.vector_norm(
            refined, dim=-1, keepdim=True
        )
        decoded = self.decoder(
            refined, projected_patch_features, global_patch_feature,
            updated_geometry, scale_anchor,
        )
        scale = torch.sigmoid(self.decoder_ownership_scale)
        decoded["ownership_logits"] = flow_logits + scale * decoded["ownership_logits"]
        if not self.training:
            decoded["ownership_logits"] = torch.where(
                k8[:, None],
                torch.full_like(decoded["ownership_logits"], -20.0),
                decoded["ownership_logits"],
            )
        decoded["flow_existence_logits"] = flow_logits
        decoded["refined_centers"] = refined
        decoded["refined_radii"] = refined_radii
        decoded["image_gate"] = torch.sigmoid(self.flow_prior.image_gate_logit)
        return decoded


def load_teacher_flow_initialization(model, checkpoint):
    state = checkpoint["model"]
    current = model.flow_prior.state_dict()
    compatible = {
        key: value for key, value in state.items()
        if key in current and current[key].shape == value.shape
    }
    result = model.flow_prior.load_state_dict(compatible, strict=False)
    return len(compatible), list(result.missing_keys), list(result.unexpected_keys)


def load_decoder_initialization(model, checkpoint):
    state = checkpoint["model"]
    current = model.decoder.state_dict()
    compatible = {
        key: value for key, value in state.items()
        if key in current and current[key].shape == value.shape
    }
    result = model.decoder.load_state_dict(compatible, strict=False)
    return len(compatible), list(result.missing_keys), list(result.unexpected_keys)
