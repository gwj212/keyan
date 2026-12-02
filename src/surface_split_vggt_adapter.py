"""Adapt the v11 continuous surface-split prior to frozen VGGT Gaussians.

This module deliberately contains no optimizer.  It is used by the Stage-B
read-only gate to establish whether the previously successful Teacher-space
surface prior can consume a VGGT visible reconstruction without falling back
to the v13 directional point lattice.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from completion_head import ObjectFrame
from teacher_3d_complement import deterministic_spatial_sample
from train_teacher_hierarchical_surface_autoencoder import build_model
from train_teacher_hierarchical_surface_autoencoder import quaternion_to_matrix


class SurfaceFeatureAdapter(nn.Module):
    """Small identity-initialized bridge from VGGT splats to v11 features.

    The large v11 surface prior stays frozen.  This module learns only the
    systematic residual between VGGT's visible Gaussian attributes and the
    Teacher-visible attributes on which v11 was trained.  A global scene token
    lets the correction depend on object shape without replacing the proven
    split decoder with another free point generator.
    """

    def __init__(self, feature_dim: int = 13, hidden_dim: int = 192):
        super().__init__()
        self.local = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.global_project = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
        )
        self.output = nn.Linear(hidden_dim * 2, feature_dim)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer(
            "maximum_delta",
            torch.tensor(
                [0.35, 0.35, 0.35, 0.75, 0.75, 0.75,
                 0.35, 0.35, 0.35, 0.35, 0.50, 0.50, 0.50]
            ),
            persistent=True,
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        local = self.local(features)
        global_feature = self.global_project(local.mean(dim=1))[:, None]
        global_feature = global_feature.expand(-1, local.shape[1], -1)
        delta = torch.tanh(self.output(torch.cat((local, global_feature), dim=-1)))
        adapted = features + delta * self.maximum_delta.to(features)
        # Preserve physically valid attribute ranges expected by v11.
        return torch.cat((
            adapted[..., :3].clamp(-1.5, 1.5),
            adapted[..., 3:6].clamp(-9.0, 1.0),
            adapted[..., 6:7].clamp(1e-5, 1.0 - 1e-5),
            adapted[..., 7:10].clamp(0.0, 1.0),
            F.normalize(adapted[..., 10:13], dim=-1, eps=1e-8),
        ), dim=-1)


def load_surface_split_model(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    config = checkpoint["config"]
    if config.get("dense_decoder_mode") != "surface_split":
        raise ValueError(
            f"expected a surface_split checkpoint, got {config.get('dense_decoder_mode')}"
        )
    model = build_model(config, device)
    model.load_state_dict(checkpoint["model"])
    model.requires_grad_(False).eval()
    return model, config


def canonical_visible_features(
    base: dict[str, torch.Tensor],
    foreground_probability: torch.Tensor,
    valid_masks: torch.Tensor,
    condition_count: int,
    feature_count: int,
):
    valid = valid_masks[:condition_count].reshape(-1).to(
        device=foreground_probability.device
    ) > 0.5
    foreground = foreground_probability[:condition_count].reshape(-1)[valid]
    if foreground.numel() != base["xyz"].shape[0]:
        raise ValueError(
            "foreground/base Gaussian count mismatch: "
            f"{foreground.numel()} != {base['xyz'].shape[0]}"
        )
    opacity = base["opacity"][:, 0].float().clamp(0.0, 1.0)
    finite = torch.isfinite(base["xyz"]).all(dim=1)
    finite &= torch.isfinite(base["scale"]).all(dim=1)
    score = foreground.float() * opacity
    candidates = torch.nonzero(finite & (opacity > 0.02), as_tuple=False)[:, 0]
    if candidates.numel() < 32:
        raise ValueError("fewer than 32 finite VGGT Gaussians are available")
    # The VGGT scene Gaussian pool contains background as well as the object.
    # A loose median threshold degenerates when most background scores are
    # close to zero: the threshold becomes zero and the v11 object encoder is
    # then given the whole scene.  v11 was trained on foreground Teacher
    # splats, so retain only the high-confidence predicted-foreground tail.
    # This uses no GT mask and remains valid at inference time.
    threshold = torch.quantile(score[candidates], 0.80)
    selected = candidates[
        (score[candidates] >= threshold)
        & (foreground[candidates] > 0.05)
    ]
    if selected.numel() < 32:
        selected = candidates[torch.topk(score[candidates], min(32, candidates.numel())).indices]

    frame_xyz = base["xyz"][selected].float()
    centre = frame_xyz.median(dim=0).values
    radius = torch.quantile(
        torch.linalg.vector_norm(frame_xyz - centre, dim=1), 0.95
    ).clamp_min(1e-4)
    selected = deterministic_spatial_sample(
        base["xyz"].float(), selected, min(feature_count, int(selected.numel()))
    )
    if selected.numel() < feature_count:
        repeats = (feature_count + selected.numel() - 1) // selected.numel()
        selected = selected.repeat(repeats)[:feature_count]

    xyz = ((base["xyz"][selected].float() - centre) / radius).clamp(-1.5, 1.5)
    scale = base["scale"][selected].float().clamp_min(1e-8)
    log_scale = (scale.log() - radius.log()).clamp(-9.0, 1.0)
    opacity = base["opacity"][selected].float().clamp(1e-5, 1.0 - 1e-5)
    color = base["color"][selected].float().clamp(0.0, 1.0)
    quaternion = F.normalize(base["rotation"][selected].float(), dim=-1, eps=1e-8)
    rotation = quaternion_to_matrix(quaternion)
    minimum_axis = torch.argmin(log_scale, dim=1)
    normal = rotation[torch.arange(rotation.shape[0], device=rotation.device), :, minimum_axis]
    normal = F.normalize(normal, dim=-1, eps=1e-8)
    features = torch.cat((xyz, log_scale, opacity, color, normal), dim=1)
    base_scale = torch.quantile(scale.amax(dim=1), 0.50).clamp_min(1e-5)
    frame = ObjectFrame(centre=centre, radius=radius, base_scale=base_scale)
    return features[None], frame, {
        "visible_candidate_count": int(candidates.numel()),
        "visible_selected_unique_count": int(torch.unique(selected).numel()),
        "visible_feature_count": int(feature_count),
        "visible_frame_radius": float(radius),
    }


def _matrix_to_quaternion(rotation: torch.Tensor) -> torch.Tensor:
    """Vectorized proper rotation matrix to normalized wxyz quaternion."""

    one = rotation.new_tensor(1.0)
    trace = rotation.diagonal(dim1=-2, dim2=-1).sum(-1)
    w = 0.5 * torch.sqrt((one + trace).clamp_min(1e-8))
    x = 0.5 * torch.sqrt(
        (one + rotation[..., 0, 0] - rotation[..., 1, 1] - rotation[..., 2, 2])
        .clamp_min(1e-8)
    )
    y = 0.5 * torch.sqrt(
        (one - rotation[..., 0, 0] + rotation[..., 1, 1] - rotation[..., 2, 2])
        .clamp_min(1e-8)
    )
    z = 0.5 * torch.sqrt(
        (one - rotation[..., 0, 0] - rotation[..., 1, 1] + rotation[..., 2, 2])
        .clamp_min(1e-8)
    )
    x = torch.copysign(x, rotation[..., 2, 1] - rotation[..., 1, 2])
    y = torch.copysign(y, rotation[..., 0, 2] - rotation[..., 2, 0])
    z = torch.copysign(z, rotation[..., 1, 0] - rotation[..., 0, 1])
    return F.normalize(torch.stack((w, x, y, z), dim=-1), dim=-1, eps=1e-8)


def transform_gaussians_similarity(gaussians, similarity, inverse=False):
    """Transform Gaussians between aligned-dataset and predicted VGGT gauges.

    The camera bridge defines ``pred = s * data @ Q.T + t``.  v11 was trained
    in the aligned-data gauge, whereas rendering happens in the predicted
    gauge.  Applying the same transform to Gaussian centres and local frames
    removes that otherwise hidden orientation-domain shift.
    """

    scale = similarity["scale"].to(gaussians["xyz"]).abs().clamp_min(1e-8)
    rotation = similarity["rotation"].to(gaussians["xyz"])
    translation = similarity["translation"].to(gaussians["xyz"])
    local_rotation = quaternion_to_matrix(
        F.normalize(gaussians["rotation"].float(), dim=-1, eps=1e-8)
    )
    result = dict(gaussians)
    if inverse:
        result["xyz"] = ((gaussians["xyz"].float() - translation) @ rotation) / scale
        mapped_rotation = rotation.T[None] @ local_rotation
        result["scale"] = gaussians["scale"].float() / scale
    else:
        result["xyz"] = scale * (gaussians["xyz"].float() @ rotation.T) + translation
        mapped_rotation = rotation[None] @ local_rotation
        result["scale"] = gaussians["scale"].float() * scale
    result["rotation"] = _matrix_to_quaternion(mapped_rotation)
    return result


def transform_object_frame(frame: ObjectFrame, similarity) -> ObjectFrame:
    scale = similarity["scale"].to(frame.centre).abs()
    rotation = similarity["rotation"].to(frame.centre)
    translation = similarity["translation"].to(frame.centre)
    return ObjectFrame(
        centre=scale * (frame.centre @ rotation.T) + translation,
        radius=frame.radius * scale,
        base_scale=frame.base_scale * scale,
    )


@torch.no_grad()
def decode_surface_split_completion(
    model,
    model_config,
    base: dict[str, torch.Tensor],
    foreground_probability: torch.Tensor,
    valid_masks: torch.Tensor,
    condition_count: int,
    feature_adapter: nn.Module | None = None,
):
    features, frame, metrics = canonical_visible_features(
        base,
        foreground_probability,
        valid_masks,
        condition_count,
        int(model_config.get("teacher_points", 8192)),
    )
    if feature_adapter is not None:
        features = feature_adapter(features)
    prediction = model(features)
    valid = prediction["dense_valid_mask"][0]
    if not bool(valid.any()):
        empty = base["xyz"].new_zeros((0,))
        return {
            "xyz": base["xyz"].new_zeros((0, 3)),
            "rotation": base["rotation"].new_zeros((0, 4)),
            "scale": base["scale"].new_zeros((0, 3)),
            "opacity": base["opacity"].new_zeros((0, 1)),
            "color": base["color"].new_zeros((0, 3)),
            "branch_id": empty.long(),
        }, frame, {**metrics, "surface_output_count": 0}

    xyz = prediction["dense_xyz"][0, valid].float() * frame.radius + frame.centre
    scale = torch.exp(prediction["dense_log_scale"][0, valid].float()) * frame.radius
    completion = {
        "xyz": xyz,
        "rotation": F.normalize(
            prediction["dense_quaternion"][0, valid].float(), dim=-1, eps=1e-8
        ),
        "scale": scale.clamp_min(1e-6),
        "opacity": prediction["dense_opacity"][0, valid].float().clamp(0.0, 0.99),
        "color": prediction["dense_rgb"][0, valid].float().clamp(0.0, 1.0),
        "branch_id": torch.zeros(int(valid.sum()), dtype=torch.long, device=xyz.device),
    }
    split_level = prediction["dense_split_level"][0, valid].float()
    metrics.update({
        "surface_output_count": int(valid.sum()),
        "surface_predicted_count": float(prediction["dense_predicted_count"][0]),
        "surface_presence_probability": float(
            prediction["dense_presence_probability"][0]
        ),
        "surface_mean_split_level": float(split_level.mean()),
        "surface_mean_opacity": float(completion["opacity"].mean()),
        "surface_mean_scale_ratio": float(
            completion["scale"].amax(dim=1).mean() / frame.radius
        ),
    })
    return completion, frame, metrics

