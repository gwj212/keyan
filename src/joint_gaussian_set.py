"""Joint visible/missing Gaussian-set utilities.

The frozen VGGT-G head produces one dense Gaussian set per input view.  A
joint decoder predicts a bounded relative Sim(3) correction for every view
from the same token memory that drives missing-surface queries.  Corrected
visible Gaussians and generated missing Gaussians can then be rendered as one
set instead of concatenating mutually inconsistent per-view gauges.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from vggt.utils.rotation import mat_to_quat, quat_to_mat


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues conversion with a stable small-angle branch."""

    angle = torch.linalg.vector_norm(axis_angle, dim=-1, keepdim=True)
    axis = axis_angle / angle.clamp_min(1e-8)
    x, y, z = axis.unbind(dim=-1)
    zero = torch.zeros_like(x)
    skew = torch.stack(
        (
            zero, -z, y,
            z, zero, -x,
            -y, x, zero,
        ),
        dim=-1,
    ).reshape(axis.shape[:-1] + (3, 3))
    identity = torch.eye(3, device=axis.device, dtype=axis.dtype)
    identity = identity.expand(axis.shape[:-1] + (3, 3))
    sine = torch.sin(angle)[..., None]
    cosine = torch.cos(angle)[..., None]
    matrix = identity + sine * skew + (1.0 - cosine) * (skew @ skew)
    # Rodrigues is numerically well behaved above, but the axis is arbitrary
    # at exactly zero.  Returning identity there also gives the desired limit.
    return torch.where((angle < 1e-7)[..., None], identity, matrix)


def apply_joint_view_gauge(
    prediction: dict,
    gauge: dict[str, torch.Tensor],
    centre: torch.Tensor,
    radius: torch.Tensor,
) -> dict:
    """Apply per-view Sim(3) residuals to every dense VGGT Gaussian.

    The camera predictions remain the common target gauge.  Optimizing merged
    input-view rendering therefore learns only relative corrections that make
    source surfaces agree in that gauge.
    """

    source_inference = prediction["gaussians"]
    # ``forward_real_k`` deliberately runs the frozen VGGT in inference mode.
    # Inference tensors cannot be saved by autograd even when they are only
    # constants in a multiplication.  Clone every renderer attribute outside
    # inference mode before combining it with learned gauge residuals.
    source = {
        key: value.float().clone()
        if torch.is_tensor(value) else value
        for key, value in source_inference.items()
    }
    xyz = source["xyz"]
    if xyz.ndim != 4:
        raise ValueError(f"expected [B,V,N,3] Gaussian xyz, got {xyz.shape}")
    batch, views = xyz.shape[:2]
    if gauge["log_scale"].shape != (batch, views):
        raise ValueError("joint gauge/view count mismatch")

    rotation = axis_angle_to_matrix(gauge["axis_angle"].float())
    scale = torch.exp(gauge["log_scale"].float())
    translation = gauge["translation_ratio"].float() * radius.float().reshape(1, 1, 1)
    centre = centre.float().reshape(1, 1, 1, 3)

    local = xyz - centre
    corrected_xyz = centre + scale[..., None, None] * torch.einsum(
        "bvij,bvnj->bvni", rotation, local
    ) + translation[..., None, :]

    gaussian_rotation = quat_to_mat(source["rotation"].float())
    corrected_rotation = torch.einsum(
        "bvij,bvnjk->bvnik", rotation, gaussian_rotation
    )
    corrected = dict(source)
    corrected["xyz"] = corrected_xyz
    corrected["rotation"] = mat_to_quat(corrected_rotation)
    corrected["scale"] = source["scale"] * scale[..., None, None]

    result = dict(prediction)
    result["gaussians"] = corrected
    result["joint_view_gauge"] = gauge
    return result


def joint_gauge_regularizer(gauge: dict[str, torch.Tensor]) -> torch.Tensor:
    """Weak identity prior; merged rendering remains the main supervision."""

    return (
        gauge["log_scale"].square().mean()
        + gauge["axis_angle"].square().sum(dim=-1).mean()
        + gauge["translation_ratio"].square().sum(dim=-1).mean()
    )


def apply_joint_patch_depth(
    prediction: dict,
    patch_depth: dict[str, torch.Tensor],
    extrinsics: torch.Tensor,
    image_hw: tuple[int, int],
) -> dict:
    """Move each source Gaussian along its own predicted camera ray."""

    source = prediction["gaussians"]
    xyz = source["xyz"].float()
    batch, views, count, _ = xyz.shape
    height, width = int(image_hw[0]), int(image_hw[1])
    if count != height * width:
        raise ValueError(f"Gaussian count {count} != image grid {height}x{width}")
    log_depth = patch_depth["log_depth_scale"].float()
    log_depth = F.interpolate(
        log_depth.reshape(batch * views, 1, *log_depth.shape[-2:]),
        (height, width), mode="bilinear", align_corners=False,
    ).reshape(batch, views, count)
    radial_scale = torch.exp(log_depth)

    rotation = extrinsics[:, :3, :3].float()
    translation = extrinsics[:, :3, 3].float()
    camera_centre = -torch.einsum(
        "vij,vj->vi", rotation.transpose(1, 2), translation
    ).reshape(1, views, 1, 3)
    corrected = dict(source)
    corrected["xyz"] = camera_centre + radial_scale[..., None] * (
        xyz - camera_centre
    )
    corrected["scale"] = source["scale"].float() * radial_scale[..., None]
    # Clone renderer constants for autograd, matching ``apply_joint_view_gauge``.
    for key in ("rotation", "opacity", "color"):
        corrected[key] = source[key].float().clone()
    result = dict(prediction)
    result["gaussians"] = corrected
    result["joint_patch_depth"] = patch_depth
    return result


def joint_patch_depth_regularizers(
    patch_depth: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    value = patch_depth["log_depth_scale"].float()
    identity = value.square().mean()
    smooth_y = (value[..., 1:, :] - value[..., :-1, :]).abs().mean()
    smooth_x = (value[..., :, 1:] - value[..., :, :-1]).abs().mean()
    return identity, smooth_x + smooth_y


@torch.no_grad()
def joint_patch_depth_statistics(
    patch_depth: dict[str, torch.Tensor],
) -> dict[str, float]:
    value = patch_depth["log_depth_scale"].float()
    scale = torch.exp(value)
    return {
        "joint_depth_scale_mean": float(scale.mean()),
        "joint_depth_scale_min": float(scale.min()),
        "joint_depth_scale_max": float(scale.max()),
        "joint_depth_log_abs_mean": float(value.abs().mean()),
    }


@torch.no_grad()
def joint_gauge_statistics(gauge: dict[str, torch.Tensor]) -> dict[str, float]:
    angle = torch.linalg.vector_norm(gauge["axis_angle"].float(), dim=-1)
    translation = torch.linalg.vector_norm(
        gauge["translation_ratio"].float(), dim=-1
    )
    scale = torch.exp(gauge["log_scale"].float())
    return {
        "joint_scale_min": float(scale.min()),
        "joint_scale_max": float(scale.max()),
        "joint_rotation_mean_deg": float(angle.mean() * 180.0 / math.pi),
        "joint_rotation_max_deg": float(angle.max() * 180.0 / math.pi),
        "joint_translation_ratio_mean": float(translation.mean()),
        "joint_translation_ratio_max": float(translation.max()),
    }

