"""Shared VGGT Gaussian camera, rendering and visibility helpers."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "vendor"), "/root/vggt"]

from co3d_geometry_helpers import object_masks, valid_canvas_mask
from tools import reconstruction as rp
from vggt.utils.gs_optimizer import ssim
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def _render_hw(size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(size, int):
        return int(size), int(size)
    return int(size[0]), int(size[1])


def prepare_cameras(
    prediction: dict,
    size: int | tuple[int, int],
    source_hw: tuple[int, int] = (518, 518),
):
    source_height, source_width = _render_hw(source_hw)
    output_height, output_width = _render_hw(size)
    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        prediction["pose_enc"].float(), (source_height, source_width)
    )
    extrinsics = extrinsics[0].float()
    intrinsics = intrinsics[0].float()
    transform = intrinsics.new_tensor(
        [
            [output_width / source_width, 0, 0],
            [0, output_height / source_height, 0],
            [0, 0, 1],
        ]
    )
    intrinsics = transform.unsqueeze(0) @ intrinsics
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    return extrinsics, intrinsics, bottom


def gate_projected_visibility(
    completion: dict,
    prediction: dict,
    sample: dict,
    frame,
    condition_count: int,
    silhouette_margin_px: int = 0,
    scale_cap_ratio: float | None = None,
    foreground_probability: torch.Tensor | None = None,
):
    """Estimate local missingness from all real condition cameras.

    A candidate is suppressed when it projects outside the observed object
    silhouette, lies in front of the VGGT depth, or coincides with a reliable
    observed surface. Candidates behind an observed surface or outside every
    condition frustum remain available for completion. P0d still uses the
    oracle training mask to isolate visibility capacity; a deployable version
    must replace it with predicted foreground support.
    """

    extrinsics, intrinsics, _ = prepare_cameras(prediction, 518)
    extrinsics = extrinsics[:condition_count]
    intrinsics = intrinsics[:condition_count]
    xyz = completion["xyz"].float()
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    camera_xyz = torch.einsum("kij,nj->kni", rotation, xyz) + translation[:, None]
    z = camera_xyz[..., 2]
    safe_z = z.clamp_min(1e-4)
    u = intrinsics[:, None, 0, 0] * camera_xyz[..., 0] / safe_z + intrinsics[:, None, 0, 2]
    v = intrinsics[:, None, 1, 1] * camera_xyz[..., 1] / safe_z + intrinsics[:, None, 1, 2]

    # `forward_frozen` runs under inference_mode. Clone here so grid_sample can
    # save fixed depth values while differentiating only through query grids.
    depth = prediction["depth"][0, :condition_count].float().clone()
    confidence = prediction["depth_conf"][0, :condition_count].float().clone()
    while depth.ndim > 3 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    while confidence.ndim > 3 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    if depth.ndim != 3 or confidence.ndim != 3:
        raise ValueError(
            f"unexpected depth/confidence shapes: {tuple(depth.shape)}, "
            f"{tuple(confidence.shape)}"
        )
    height, width = depth.shape[-2:]
    # Cameras are decoded for the 518 canvas; scale projection coordinates if
    # a future VGGT depth head returns another spatial resolution.
    u = u * ((width - 1) / 517.0)
    v = v * ((height - 1) / 517.0)
    grid = torch.stack(
        (2.0 * u / max(width - 1, 1) - 1.0, 2.0 * v / max(height - 1, 1) - 1.0),
        dim=-1,
    )[:, :, None]

    sampled_depth = F.grid_sample(
        depth[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0]
    sampled_confidence = F.grid_sample(
        confidence[:, None], grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0]
    if foreground_probability is None:
        foreground = sample["object_mask"][:condition_count, None].float().to(xyz.device)
    else:
        foreground = foreground_probability[:condition_count, None].float().to(xyz.device)
    margin = max(0, int(silhouette_margin_px))
    if margin:
        # Erode foreground support so a completion Gaussian centre must remain
        # away from the observed silhouette boundary. This is a conservative
        # post-hoc guard against finite splat footprints creating a halo.
        foreground = 1.0 - F.max_pool2d(
            1.0 - foreground,
            kernel_size=2 * margin + 1,
            stride=1,
            padding=margin,
        )
    sampled_foreground = F.grid_sample(
        foreground, grid, mode="bilinear", padding_mode="zeros", align_corners=True
    )[:, 0, :, 0].clamp(0.0, 1.0)

    in_bounds = (
        (z > 1e-4)
        & (grid[:, :, 0, 0].abs() <= 1.0)
        & (grid[:, :, 0, 1].abs() <= 1.0)
        & torch.isfinite(sampled_depth)
        & (sampled_depth > 1e-4)
    )
    valid_confidence = confidence.flatten(1).clamp_min(0.0)
    confidence_scale = torch.quantile(valid_confidence, 0.5, dim=1).clamp_min(1e-6)
    confidence_weight = 0.5 + 0.5 * torch.sqrt(
        (sampled_confidence.clamp_min(0.0) / confidence_scale[:, None]).clamp(0.0, 1.0)
    )

    tolerance = 0.02 * sampled_depth.abs() + 0.03 * frame.radius
    temperature = 0.01 * sampled_depth.abs() + 0.015 * frame.radius
    surface_or_front = torch.sigmoid(
        (sampled_depth + tolerance - z) / temperature.clamp_min(1e-4)
    )
    # Outside the observed silhouette is always protected. Inside it, depth
    # and confidence decide whether the query is observed/front-facing versus
    # safely occluded behind the measured surface.
    observed_probability = (
        (1.0 - sampled_foreground)
        + sampled_foreground * confidence_weight * surface_or_front
    )
    observed_probability = observed_probability * in_bounds.float()
    missing_gate = (1.0 - observed_probability.amax(dim=0)).clamp(0.0, 1.0)
    result = dict(completion)
    result["opacity"] = completion["opacity"] * missing_gate[:, None]
    if scale_cap_ratio is not None:
        reference = (
            frame.extents.min() if getattr(frame, "extents", None) is not None
            else frame.radius
        )
        cap = reference * float(scale_cap_ratio)
        result["scale"] = completion["scale"].clamp(max=cap)
    return result, missing_gate


def rasterize(
    gaussians: dict,
    extrinsic,
    intrinsic,
    bottom,
    size: int | tuple[int, int],
):
    from gsplat import rasterization

    height, width = _render_hw(size)
    viewmat = torch.cat((extrinsic, bottom), dim=0).unsqueeze(0)
    rendered, alpha, _ = rasterization(
        means=gaussians["xyz"],
        quats=gaussians["rotation"],
        scales=gaussians["scale"],
        opacities=gaussians["opacity"].squeeze(-1),
        colors=gaussians["color"],
        viewmats=viewmat,
        Ks=intrinsic.unsqueeze(0),
        width=width,
        height=height,
        sh_degree=None,
        near_plane=0.01,
        far_plane=1e10,
    )
    rgb = rendered[0, :, :, :3].permute(2, 0, 1).clamp(0, 1)
    return rgb, alpha[0, :, :, 0].clamp(0, 1)


def view_metrics(rgb, alpha, target, target_mask, valid_mask=None):
    if valid_mask is None:
        valid_mask = torch.ones_like(target_mask)
    valid_mask = valid_mask.to(rgb.device).float().clamp(0.0, 1.0)
    valid_pixels = valid_mask.sum().clamp_min(1.0)
    per_pixel_l1 = (rgb - target).abs().mean(0)
    per_pixel_mse = ((rgb - target) ** 2).mean(0)
    l1 = (per_pixel_l1 * valid_mask).sum() / valid_pixels
    mse = (per_pixel_mse * valid_mask).sum() / valid_pixels

    # mask_crop is rectangular for uCO3D aspect-ratio padding. Compute SSIM
    # on the observed crop so invalid black canvas cannot inflate or depress it.
    active = torch.nonzero(valid_mask > 0.5, as_tuple=False)
    if active.numel():
        top_left = active.amin(dim=0)
        bottom_right = active.amax(dim=0) + 1
        y0, x0 = [int(value) for value in top_left]
        y1, x1 = [int(value) for value in bottom_right]
        dssim = 1.0 - ssim(
            rgb[None, :, y0:y1, x0:x1], target[None, :, y0:y1, x0:x1]
        )
    else:
        dssim = 1.0 - ssim(rgb[None], target[None])

    object_mask = target_mask.to(rgb.device).float() * valid_mask
    pixels = object_mask.sum().clamp_min(1.0)
    object_l1 = (per_pixel_l1 * object_mask).sum() / pixels
    object_mse = (per_pixel_mse * object_mask).sum() / pixels
    # Composite the prediction into the ground-truth background so the SSIM
    # gradient is restricted to the target object.  This avoids teaching a
    # 360-degree object completion model to explain unmodelled target-view
    # background while retaining a structural loss inside the object mask.
    object_prediction = rgb * object_mask[None] + target * (1.0 - object_mask[None])
    object_dssim = 1.0 - ssim(object_prediction[None], target[None])
    alpha_mean = (alpha * object_mask).sum() / pixels
    return {
        "loss": 0.8 * l1 + 0.2 * dssim,
        "object_loss": object_l1,
        "object_dssim_loss": object_dssim,
        "psnr": float(-10.0 * torch.log10(mse.clamp_min(1e-10))),
        "ssim": float(1.0 - dssim),
        "l1": float(l1),
        "object_psnr": float(-10.0 * torch.log10(object_mse.clamp_min(1e-10))),
        "object_l1": float(object_l1),
        "object_alpha": float(alpha_mean),
        "empty_view": float(alpha_mean < 0.10),
    }


def aggregate(rows):
    result = {}
    if not rows:
        return result
    for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1", "object_alpha", "empty_view"):
        result[key] = float(np.mean([row[key] for row in rows]))
    result["views"] = len(rows)
    return result
