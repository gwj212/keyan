#!/usr/bin/env python3
"""Small-scale real-K pilot for a unified visibility-complement Gaussian field.

The frozen VGGT-G prediction supplies geometry tokens, cameras, depth and
foreground support.  A single trainable field emits both missing 360 object
Gaussians and background Gaussians restricted to the union of real input
frusta.  No generated image slots and no oracle proposal masks are used.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"),
    str(VENDOR / "uco3d"),
    str(VENDOR),
    "/root/vggt",
    "/root/genvggt360/vendor",
]

from tools import reconstruction as rp
from uco3d import render_splats
from completion_head import ObjectFrame, append_completion, estimate_anisotropic_frame, predicted_foreground_probability
from gaussian_render_helpers import prepare_cameras, rasterize
from train_anisotropic_real_k import (
    align_dataset_cameras,
    balanced_validation_records,
    dataset_cameras,
    forward_real_k,
    load_real_sample,
    render_condition_rgb,
    render_condition_metrics,
    render_external,
    scale_intrinsics,
)
from co3d_geometry_helpers import valid_canvas_mask
from train_geodiff_vggt_stage1 import scene_gaussians
from vggt.utils.gs_optimizer import ssim
from vggt.models.vggt import VGGT
from visibility_complement_field import (
    VisibilityComplementGaussianField,
    build_frustum_background_support,
    gate_visibility_complement,
    select_branch,
)
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from teacher_3d_complement import (
    complement_set_loss,
    ordered_multisurface_loss,
    teacher_latent_descriptor,
    teacher_ray_distillation_loss,
)


UCO3D_ADAPTER = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=PROJECT / "configs/visibility_complement40.json")
    parser.add_argument(
        "--protocol", type=Path,
        default=Path("/root/genvggt360/legacy/co3d_protocol.json"),
    )
    parser.add_argument(
        "--stage2a", type=Path,
        default=Path("/root/genvggt360/outputs/stage2a_full_v4/best.pt"),
    )
    parser.add_argument(
        "--initial-object-head", type=Path,
        default=PROJECT / "outputs/p3_anisotropic_real7700_v2/completion_head.pt",
    )
    parser.add_argument("--initial-field", type=Path)
    parser.add_argument("--resume-checkpoint", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--train-scenes", type=int)
    parser.add_argument("--validation-scenes", type=int)
    parser.add_argument("--background-opacity-multiplier", type=float)
    parser.add_argument("--object-opacity-multiplier", type=float)
    parser.add_argument("--object-scale-cap-ratio", type=float)
    parser.add_argument("--object-silhouette-power", type=float)
    parser.add_argument("--object-silhouette-margin-px", type=int)
    parser.add_argument("--object-footprint-sigma", type=float)
    parser.add_argument("--foreground-quantile", type=float)
    parser.add_argument("--background-opacity-k-power", type=float)
    parser.add_argument("--extra-target-dssim-weight", type=float)
    parser.add_argument("--condition-dssim-weight", type=float)
    parser.add_argument("--condition-distill-weight", type=float)
    parser.add_argument("--coverage-weight-multiplier", type=float)
    parser.add_argument("--opacity-sparsity-weight", type=float)
    parser.add_argument("--active-support-weight", type=float)
    parser.add_argument("--complement-rank-weight", type=float)
    parser.add_argument("--opacity-gate-gradient-floor", type=float)
    parser.add_argument("--teacher-object-weight", type=float)
    parser.add_argument("--teacher-3d-complement-weight", type=float)
    parser.add_argument("--teacher-3d-coverage-only", action="store_true")
    parser.add_argument("--teacher-geometry-only", action="store_true")
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--uco3d-root", type=Path)
    parser.add_argument("--uco3d-protocol-dir", type=Path)
    return parser.parse_args()


def load_model_and_field(args, config, device):
    checkpoint = torch.load(args.stage2a, map_location="cpu")
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    rp.load_reconstruction_checkpoint(model, Path("/root/vggt/ckpts/ckpt.pth"))
    model.load_state_dict(checkpoint["vggt_state"], strict=False)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True
    del checkpoint
    field = VisibilityComplementGaussianField(
        token_dim=2048,
        query_dim=int(config["query_dim"]),
        object_query_count=int(config["object_query_count"]),
        background_query_count=int(config["background_query_count"]),
        adaptive_children_per_parent=int(config.get("adaptive_children_per_parent", 0)),
        adaptive_opacity_gain=bool(config.get("adaptive_opacity_gain", False)),
        adaptive_child_offset_radius_ratio=float(
            config.get("adaptive_child_offset_radius_ratio", 0.0)
        ),
        learn_child_visibility_power=bool(
            config.get("learn_child_visibility_power", False)
        ),
        child_visibility_power_init=float(
            config.get("child_visibility_power_init", 2.0)
        ),
        adaptive_child_anchor_radius=bool(
            config.get("adaptive_child_anchor_radius", False)
        ),
        child_anchor_radius_min_ratio=float(
            config.get("child_anchor_radius_min_ratio", 0.002)
        ),
        object_child_anchor_radius_max_ratio=float(
            config.get("object_child_anchor_radius_max_ratio", 0.12)
        ),
        background_child_anchor_radius_max_ratio=float(
            config.get("background_child_anchor_radius_max_ratio", 0.04)
        ),
        learn_anchor_k_scale=bool(config.get("learn_anchor_k_scale", False)),
        independent_directional_slots=int(
            config.get("independent_directional_slots", 0)
        ),
        independent_radial_min_ratio=float(
            config.get("independent_radial_min_ratio", 0.03)
        ),
        independent_radial_max_ratio=float(
            config.get("independent_radial_max_ratio", 3.0)
        ),
        independent_local_bound_ratio=float(
            config.get("independent_local_bound_ratio", 0.15)
        ),
        independent_use_foreground_gauge=bool(
            config.get("independent_use_foreground_gauge", False)
        ),
        independent_log_residual_bound=float(
            config.get("independent_log_residual_bound", 0.30)
        ),
        independent_visibility_power=float(
            config.get("independent_visibility_power", 1.0)
        ),
        independent_topk_budget=int(config.get("independent_topk_budget", 0)),
        generative_latent_dim=int(config.get("generative_latent_dim", 0)),
        generative_latent_scale=float(
            config.get("generative_latent_scale", 0.25)
        ),
        teacher_geometry_descriptor_dim=int(
            config.get("teacher_geometry_descriptor_dim", 0)
        ),
        generative_directional_geometry=bool(
            config.get("generative_directional_geometry", False)
        ),
        generative_density_children_per_slot=int(
            config.get("generative_density_children_per_slot", 0)
        ),
        generative_density_radius_ratio=float(
            config.get("generative_density_radius_ratio", 0.04)
        ),
        generative_density_topk_budget=int(
            config.get("generative_density_topk_budget", 0)
        ),
        joint_view_gauge_correction=bool(
            config.get("joint_view_gauge_correction", False)
        ),
        joint_gauge_scale_bound=float(
            config.get("joint_gauge_scale_bound", 0.12)
        ),
        joint_gauge_rotation_bound_degrees=float(
            config.get("joint_gauge_rotation_bound_degrees", 12.0)
        ),
        joint_gauge_translation_bound_ratio=float(
            config.get("joint_gauge_translation_bound_ratio", 0.12)
        ),
        joint_patch_depth_correction=bool(
            config.get("joint_patch_depth_correction", False)
        ),
        joint_patch_log_depth_bound=float(
            config.get("joint_patch_log_depth_bound", 0.25)
        ),
    ).to(device)
    warm_start = []
    initial_path = args.resume_checkpoint or args.initial_field
    if initial_path is not None:
        initial = torch.load(initial_path, map_location="cpu")
        source = initial.get("field", initial)
        if (
            int(config.get("adaptive_children_per_parent", 0)) > 0
            or bool(config.get("adaptive_opacity_gain", False))
            or bool(config.get("learn_child_visibility_power", False))
            or bool(config.get("adaptive_child_anchor_radius", False))
            or bool(config.get("learn_anchor_k_scale", False))
            or int(config.get("independent_directional_slots", 0)) > 0
            or int(config.get("generative_latent_dim", 0)) > 0
            or bool(config.get("generative_directional_geometry", False))
            or int(config.get("generative_density_children_per_slot", 0)) > 0
            or bool(config.get("joint_view_gauge_correction", False))
            or bool(config.get("joint_patch_depth_correction", False))
        ):
            incompatible = field.load_state_dict(source, strict=False)
            unexpected = list(incompatible.unexpected_keys)
            if unexpected:
                raise RuntimeError(f"unexpected adaptive warm-start keys: {unexpected}")
            warm_start = [
                "resume_checkpoint" if args.resume_checkpoint else "complete_visibility_complement_field",
                *[f"new:{name}" for name in incompatible.missing_keys],
            ]
        else:
            field.load_state_dict(source)
            warm_start = [
                "resume_checkpoint" if args.resume_checkpoint else "complete_visibility_complement_field"
            ]
    elif args.initial_object_head.exists():
        warm_start = field.load_object_warm_start(
            torch.load(args.initial_object_head, map_location="cpu")
        )
    return model, field, warm_start


def load_sample(record, protocol, step, k, config, policy):
    if protocol.get("source") == "uco3d_vggt360_v1":
        if UCO3D_ADAPTER is None:
            raise RuntimeError("uCO3D adapter was not initialized")
        return UCO3D_ADAPTER.load_sample(
            record,
            step=step,
            condition_count=k,
            target_count=int(config["target_views"]),
            policy=policy,
        )
    sample = load_real_sample(record, protocol, step, k, config, policy)
    sample["target_valid"] = valid_canvas_mask(sample["target_views"])
    return sample


@torch.no_grad()
def predicted_directional_radial_gauge(
    prediction,
    foreground,
    valid_masks,
    condition_count,
    frame,
    directions,
):
    """Estimate an inference-available surface radius for every direction.

    Visible directions use confidence-weighted VGGT foreground points. Empty
    (unobserved) directions fall back to the robust global p75 radius. The
    result is normalized by the same predicted object-frame radius used by the
    decoder; no teacher, target mask, or held-out view is consulted.
    """

    xyz = prediction["gaussians"]["xyz"][0, :condition_count].float()
    probability = foreground[:condition_count].reshape(condition_count, -1).to(
        xyz.device
    )
    height, width = (int(value) for value in foreground.shape[-2:])
    valid = F.interpolate(
        valid_masks[:condition_count, None].float().to(xyz.device),
        (height, width),
        mode="nearest",
    )[:, 0].reshape(condition_count, -1) > 0.5
    keep = valid & (probability >= 0.20)
    points = xyz[keep]
    weights = probability[keep].clamp_min(1e-3)
    delta = points - frame.centre
    radius = torch.linalg.vector_norm(delta, dim=-1) / frame.radius.clamp_min(1e-6)
    finite = torch.isfinite(radius) & (radius > 0.01) & (radius < 5.0)
    delta, radius, weights = delta[finite], radius[finite], weights[finite]
    if radius.numel() < 64:
        return directions.new_full(
            (directions.shape[0],), 0.80, dtype=torch.float32
        )
    unit = F.normalize(delta, dim=-1)
    global_radius = torch.quantile(radius, 0.75).clamp(0.05, 2.0)
    radius_sum = radius.new_zeros(directions.shape[0])
    weight_sum = radius.new_zeros(directions.shape[0])
    for start in range(0, len(unit), 2048):
        stop = min(start + 2048, len(unit))
        nearest = torch.argmax(unit[start:stop] @ directions.T, dim=-1)
        radius_sum.scatter_add_(
            0, nearest, radius[start:stop] * weights[start:stop]
        )
        weight_sum.scatter_add_(0, nearest, weights[start:stop])
    directional = radius_sum / weight_sum.clamp_min(1e-6)
    directional = torch.where(
        weight_sum >= 0.20,
        directional,
        global_radius.expand_as(directional),
    )
    # A single noisy predicted point must not create an arbitrary surface.
    directional = directional.clamp(global_radius * 0.5, global_radius * 1.5)
    return directional.clamp(0.05, 2.0)


@torch.no_grad()
def expand_teacher_directional_descriptor(
    descriptor: torch.Tensor,
    canonical_directions: torch.Tensor,
) -> torch.Tensor:
    """Expand the compact Teacher descriptor onto every object query.

    ``teacher_latent_descriptor`` stores occupancy followed by an
    occupancy-gated log-radius value on an evenly sampled subset of the
    canonical Fibonacci directions. This transfers those values to their
    nearest full-resolution object direction without inventing image-space
    correspondence or consulting the held-out split.
    """

    if descriptor.ndim != 1 or descriptor.numel() % 2 != 0:
        raise ValueError(
            "Teacher directional descriptor must be a flat, even-length tensor"
        )
    direction_count = descriptor.numel() // 2
    if direction_count <= 0 or direction_count > canonical_directions.shape[0]:
        raise ValueError(
            "Teacher descriptor has an invalid directional resolution: "
            f"{direction_count} for {canonical_directions.shape[0]} queries"
        )
    direction_indices = torch.linspace(
        0,
        canonical_directions.shape[0] - 1,
        direction_count,
        device=canonical_directions.device,
    ).round().long()
    teacher_directions = canonical_directions[direction_indices]
    nearest = torch.argmax(
        canonical_directions @ teacher_directions.T,
        dim=-1,
    )
    occupancy = descriptor[:direction_count][nearest]
    radius = descriptor[direction_count:][nearest]
    return torch.stack((occupancy, radius), dim=-1)


def decode_field(
    field,
    prediction,
    tokens,
    sample,
    config,
    posterior_tokens=None,
    sample_latent=False,
    force_prior=False,
    latent_override=None,
    directional_geometry_override=None,
):
    k = sample["condition_count"]
    image_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    token_hw = (image_hw[0] // 14, image_hw[1] // 14)
    foreground = predicted_foreground_probability(
        prediction,
        sample["valid"],
        k,
        foreground_quantile=float(config.get("foreground_quantile", 0.68)),
    )
    estimated = estimate_anisotropic_frame(prediction, foreground, sample["valid"], k)
    # P3 ablation selected isotropic soft support.  Keep that accepted object
    # support while the new variable under test is the background field.
    frame = ObjectFrame(
        centre=estimated.centre, radius=estimated.radius, base_scale=estimated.base_scale
    )
    extrinsics, intrinsics, _ = prepare_cameras(
        prediction, image_hw, source_hw=image_hw
    )
    background_xyz, background_scale = build_frustum_background_support(
        prediction, foreground, sample["valid"], extrinsics[:k], intrinsics[:k], frame,
        int(config["background_query_count"]),
        camera_hw=image_hw,
    )
    object_radial_gauge = None
    if bool(config.get("independent_use_foreground_gauge", False)):
        object_radial_gauge = predicted_directional_radial_gauge(
            prediction,
            foreground,
            sample["valid"],
            k,
            frame,
            field.object_directions,
        )
    raw = field(
        tokens[:, :k],
        frame,
        background_xyz,
        background_scale,
        object_radial_gauge=object_radial_gauge,
        posterior_tokens=posterior_tokens,
        sample_latent=sample_latent,
        force_prior=force_prior,
        latent_override=latent_override,
        latent_object_only=bool(
            config.get("generative_latent_object_only", False)
        ),
        directional_geometry_override=directional_geometry_override,
        token_hw=token_hw,
    )
    visibility_power_by_k = config.get("independent_visibility_power_by_k")
    if visibility_power_by_k is not None and "is_independent" in raw:
        raw["independent_visibility_power"] = raw["opacity"].new_tensor(
            float(visibility_power_by_k[str(k)])
        )
    background_opacity = float(config.get("background_opacity_multiplier", 0.10))
    k_power = float(config.get("background_opacity_k_power", 0.0))
    if k_power > 0.0:
        background_opacity *= min(1.0, (k / 4.0) ** k_power)
    condition_base_alpha = None
    if bool(config.get("independent_base_alpha_occlusion_gate", False)):
        gate_size = int(config.get("render_size", 192))
        base = scene_gaussians(prediction, sample["valid"])
        gate_extrinsics, gate_intrinsics, gate_bottom = prepare_cameras(
            prediction, gate_size
        )
        condition_base_alpha = torch.stack([
            rasterize(
                base,
                gate_extrinsics[index],
                gate_intrinsics[index],
                gate_bottom,
                gate_size,
            )[1]
            for index in range(k)
        ])
    object_opacity_multiplier = float(
        config.get("object_opacity_multiplier", 1.0)
    )
    object_opacity_by_k = config.get("object_opacity_multiplier_by_k")
    if object_opacity_by_k is not None:
        object_opacity_multiplier = float(object_opacity_by_k[str(k)])
    completion, missing = gate_visibility_complement(
        raw,
        prediction,
        foreground,
        k,
        frame,
        condition_base_alpha=condition_base_alpha,
        condition_base_alpha_footprint=bool(
            config.get("independent_base_alpha_footprint_gate", False)
        ),
        object_scale_cap_ratio=float(config.get("object_scale_cap_ratio", 0.04)),
        object_silhouette_power=float(config.get("object_silhouette_power", 1.0)),
        object_silhouette_margin_px=int(
            config.get("object_silhouette_margin_px", 0)
        ),
        object_footprint_sigma=float(config.get("object_footprint_sigma", 0.0)),
        object_opacity_multiplier=object_opacity_multiplier,
        background_scale_cap_ratio=float(
            config.get("background_scale_cap_ratio", 0.015)
        ),
        background_opacity_multiplier=background_opacity,
        opacity_gate_gradient_floor=float(
            config.get("opacity_gate_gradient_floor", 0.0)
        ),
        apply_visibility_gate=not bool(
            config.get("disable_visibility_gate", False)
        ),
        image_hw=image_hw,
    )
    return completion, missing, foreground, frame, raw


def background_masks(sample, size, device):
    valid = F.interpolate(
        sample["target_valid"][:, None].float().to(device), (size, size), mode="nearest"
    )[:, 0]
    obj = F.interpolate(
        sample["target_mask"][:, None].float().to(device), (size, size), mode="nearest"
    )[:, 0]
    dilated = F.max_pool2d(obj[:, None], 9, stride=1, padding=4)[:, 0]
    return valid * (1.0 - dilated), obj


def valid_image_l1(left, right, valid):
    pixels = valid.sum().clamp_min(1.0)
    return ((left - right).abs().mean(0) * valid).sum() / pixels


def valid_image_dssim(left, right, valid):
    active = torch.nonzero(valid > 0.5, as_tuple=False)
    if not active.numel():
        return 1.0 - ssim(left[None], right[None])
    top_left = active.amin(dim=0)
    bottom_right = active.amax(dim=0) + 1
    y0, x0 = [int(value) for value in top_left]
    y1, x1 = [int(value) for value in bottom_right]
    return 1.0 - ssim(
        left[None, :, y0:y1, x0:x1], right[None, :, y0:y1, x0:x1]
    )


def background_image_terms(target_values, sample, size):
    device = target_values[0][2].device
    backgrounds, _ = background_masks(sample, size, device)
    losses, alphas, black_rates = [], [], []
    for slot, value in enumerate(target_values):
        rgb, alpha = value[2], value[3]
        target = F.interpolate(
            sample["target_gt"][slot : slot + 1].float().to(device),
            (size, size), mode="bilinear", align_corners=False, antialias=True,
        )[0]
        mask = backgrounds[slot]
        pixels = mask.sum().clamp_min(1.0)
        losses.append(((rgb - target).abs().mean(0) * mask).sum() / pixels)
        alphas.append((alpha * mask).sum() / pixels)
        black_rates.append((((rgb.mean(0) < 0.02).float() * mask).sum() / pixels))
    return torch.stack(losses), torch.stack(alphas), torch.stack(black_rates)


def background_branch_regularizers(
    completion, sample, extrinsics, intrinsics, size,
):
    branch = select_branch(completion, 1)
    intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    backgrounds, objects = background_masks(sample, size, extrinsics.device)
    coverage, object_leakage = [], []
    for slot in range(len(extrinsics)):
        _, alpha = rasterize(branch, extrinsics[slot], intrinsics[slot], bottom, size)
        bg_pixels = backgrounds[slot].sum().clamp_min(1.0)
        obj_pixels = objects[slot].sum().clamp_min(1.0)
        coverage.append((alpha * backgrounds[slot]).sum() / bg_pixels)
        object_leakage.append((alpha * objects[slot]).sum() / obj_pixels)
    return torch.stack(coverage), torch.stack(object_leakage)


def object_branch_regularizers(completion, sample, extrinsics, intrinsics, size):
    branch = select_branch(completion, 0)
    intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    _, objects = background_masks(sample, size, extrinsics.device)
    coverage, leakage = [], []
    for slot in range(len(extrinsics)):
        _, alpha = rasterize(branch, extrinsics[slot], intrinsics[slot], bottom, size)
        pixels = objects[slot].sum().clamp_min(1.0)
        dilated = F.max_pool2d(objects[slot][None, None], 9, stride=1, padding=4)[0, 0]
        outside = 1.0 - dilated
        coverage.append((alpha * objects[slot]).sum() / pixels)
        leakage.append((alpha * outside).sum() / outside.sum().clamp_min(1.0))
    return torch.stack(coverage), torch.stack(leakage)


def region_rows(values, sample, size):
    backgrounds, _ = background_masks(sample, size, values[0][2].device)
    rows = []
    for slot, value in enumerate(values):
        rgb, alpha = value[2], value[3]
        target = F.interpolate(
            sample["target_gt"][slot : slot + 1].float().to(rgb.device),
            (size, size), mode="bilinear", align_corners=False, antialias=True,
        )[0]
        mask = backgrounds[slot]
        pixels = mask.sum().clamp_min(1.0)
        mse = (((rgb - target).square().mean(0)) * mask).sum() / pixels
        l1 = (((rgb - target).abs().mean(0)) * mask).sum() / pixels
        rows.append({
            "background_psnr": float(-10 * torch.log10(mse.clamp_min(1e-10))),
            "background_l1": float(l1),
            "background_alpha": float((alpha * mask).sum() / pixels),
            "background_black_rate": float(((rgb.mean(0) < 0.02).float() * mask).sum() / pixels),
        })
    return rows


def aggregate(rows):
    if not rows:
        return {}
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def save_render_comparison(path, sample, baseline_values, candidate_values, size):
    """Save valid-canvas GT/baseline/candidate/error rows for visual auditing."""

    targets = F.interpolate(
        sample["target_gt"].float(),
        (size, size), mode="bilinear", align_corners=False, antialias=True,
    )
    valids = F.interpolate(
        sample["target_valid"][:, None].float(),
        (size, size), mode="nearest",
    )[:, 0] > 0.5
    rows = []
    for index, (baseline, candidate) in enumerate(
        zip(baseline_values, candidate_values)
    ):
        target = targets[index].permute(1, 2, 0).cpu().numpy()
        base = baseline[2].detach().permute(1, 2, 0).cpu().numpy()
        cand = candidate[2].detach().permute(1, 2, 0).cpu().numpy()
        valid = valids[index].cpu().numpy()
        base_error = np.abs(base - target).mean(axis=2)
        cand_error = np.abs(cand - target).mean(axis=2)

        def rgb(value):
            value = np.clip(value.copy(), 0.0, 1.0)
            value[~valid] = 0.35
            return (value * 255.0).astype(np.uint8)

        def heat(value):
            value = np.clip(value / 0.5, 0.0, 1.0)
            result = np.stack((value, 0.15 * (1.0 - value), 1.0 - value), axis=2)
            result[~valid] = 0.35
            return (result * 255.0).astype(np.uint8)

        row = np.concatenate(
            (rgb(target), rgb(base), rgb(cand), heat(base_error), heat(cand_error)),
            axis=1,
        )
        header = np.zeros((20, row.shape[1], 3), dtype=np.uint8)
        image = Image.fromarray(np.concatenate((header, row), axis=0))
        draw = ImageDraw.Draw(image)
        frame_number = sample["target_views"][index].get("frame_number", index)
        draw.text(
            (3, 2),
            "valid GT | VGGT-G | completion | baseline error | completion error "
            f"frame={frame_number}",
            fill="white",
        )
        rows.append(np.asarray(image))
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def save_input_target_render_comparison(
    path, sample, baseline_values, candidate_values, size
):
    """Save real inputs followed by target-GT/base-render/candidate-render rows."""

    inputs = F.interpolate(
        sample["condition_gt"].float(),
        (size, size), mode="bilinear", align_corners=False, antialias=True,
    )
    input_valid = F.interpolate(
        sample["valid"][:, None].float(), (size, size), mode="nearest"
    )[:, 0] > 0.5
    targets = F.interpolate(
        sample["target_gt"].float(),
        (size, size), mode="bilinear", align_corners=False, antialias=True,
    )
    target_valid = F.interpolate(
        sample["target_valid"][:, None].float(), (size, size), mode="nearest"
    )[:, 0] > 0.5

    def rgb(value, valid):
        value = np.clip(value.copy(), 0.0, 1.0)
        value[~valid] = 0.35
        return (value * 255.0).astype(np.uint8)

    panel_width = 3 * size
    rows = []
    input_panels = []
    for index in range(len(inputs)):
        value = inputs[index].permute(1, 2, 0).cpu().numpy()
        input_panels.append(rgb(value, input_valid[index].cpu().numpy()))
    while len(input_panels) < 3:
        input_panels.append(np.full((size, size, 3), 89, dtype=np.uint8))
    # K=2 is the primary visual audit. For larger K, show the first three
    # inputs here rather than shrinking them into unreadable thumbnails.
    input_row = np.concatenate(input_panels[:3], axis=1)
    input_header = np.zeros((24, panel_width, 3), dtype=np.uint8)
    input_image = Image.fromarray(np.concatenate((input_header, input_row), axis=0))
    draw = ImageDraw.Draw(input_image)
    draw.text(
        (3, 3),
        f"REAL INPUT VIEWS (K={len(inputs)}) | input 1 | input 2 | input 3/blank",
        fill="white",
    )
    rows.append(np.asarray(input_image))

    for index, (baseline, candidate) in enumerate(
        zip(baseline_values, candidate_values)
    ):
        valid = target_valid[index].cpu().numpy()
        target = rgb(targets[index].permute(1, 2, 0).cpu().numpy(), valid)
        base = rgb(baseline[2].detach().permute(1, 2, 0).cpu().numpy(), valid)
        cand = rgb(candidate[2].detach().permute(1, 2, 0).cpu().numpy(), valid)
        row = np.concatenate((target, base, cand), axis=1)
        header = np.zeros((24, panel_width, 3), dtype=np.uint8)
        image = Image.fromarray(np.concatenate((header, row), axis=0))
        draw = ImageDraw.Draw(image)
        frame_number = sample["target_views"][index].get("frame_number", index)
        draw.text(
            (3, 3),
            "TARGET GT | VGGT-G RENDER | V11 COMPLETION RENDER "
            f"(target frame={frame_number})",
            fill="white",
        )
        rows.append(np.asarray(image))

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(rows, axis=0)).save(path)


def paired_evaluate(model, field, records, protocol, config, output, device, dtype):
    rows = defaultdict(list)
    condition_rows = defaultdict(list)
    size = int(config["render_size"])
    field.eval()
    for scene_index, record in enumerate(records):
        for k in [int(value) for value in config["condition_counts"]]:
            sample = load_sample(record, protocol, 300000 + scene_index, k, config, "distributed")
            prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
            with torch.inference_mode():
                completion, missing, _, frame, _ = decode_field(
                    field, prediction, tokens, sample, config
                )
                target_extrinsics, target_intrinsics, _ = align_dataset_cameras(
                    prediction,
                    sample,
                    frame,
                    device,
                    mode=str(config.get("camera_alignment_mode", "legacy")),
                )
                rendered_values = {}
                for variant, payload in (("baseline", None), ("candidate", completion)):
                    rendered, values = render_external(
                        prediction, sample, payload, target_extrinsics, target_intrinsics, size
                    )
                    rendered_values[variant] = values
                    regions = region_rows(values, sample, size)
                    for general, region in zip(rendered, regions):
                        rows[(variant, k)].append({**general, **region})
                    condition_rows[(variant, k)].extend(
                        render_condition_metrics(prediction, sample, payload, size)
                    )
                if scene_index < 3:
                    comparison_path = (
                        output / "comparisons" / f"{record['scene']}_k{k}.png"
                    )
                    if config.get("comparison_layout") == "input_target_render":
                        save_input_target_render_comparison(
                            comparison_path,
                            sample,
                            rendered_values["baseline"],
                            rendered_values["candidate"],
                            size,
                        )
                    else:
                        save_render_comparison(
                            comparison_path,
                            sample,
                            rendered_values["baseline"],
                            rendered_values["candidate"],
                            size,
                        )
            print(f"EVAL {scene_index + 1}/{len(records)} {record['scene']} K={k}", flush=True)
            del sample, prediction, completion
            torch.cuda.empty_cache()
    metrics, deltas = {}, {}
    for k in [int(value) for value in config["condition_counts"]]:
        metrics[f"baseline_k{k}"] = aggregate(rows[("baseline", k)])
        metrics[f"candidate_k{k}"] = aggregate(rows[("candidate", k)])
        metrics[f"baseline_condition_k{k}"] = aggregate(condition_rows[("baseline", k)])
        metrics[f"candidate_condition_k{k}"] = aggregate(condition_rows[("candidate", k)])
        deltas[f"k{k}"] = {
            key: metrics[f"candidate_k{k}"][key] - metrics[f"baseline_k{k}"][key]
            for key in metrics[f"baseline_k{k}"]
        }
        deltas[f"condition_k{k}"] = {
            key: metrics[f"candidate_condition_k{k}"][key]
            - metrics[f"baseline_condition_k{k}"][key]
            for key in metrics[f"baseline_condition_k{k}"]
        }
    result = {
        "metrics": metrics,
        "deltas": deltas,
        "rows": {f"{variant}_k{k}": value for (variant, k), value in rows.items()},
        "condition_rows": {
            f"{variant}_k{k}": value for (variant, k), value in condition_rows.items()
        },
        "real_input_only": True,
        "mvgen_instantiated": False,
        "oracle_proposal_mask_used": False,
        "target_masks_used_for_supervision_and_metrics_only": True,
        "test_split_accessed": False,
    }
    (output / "paired_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    global UCO3D_ADAPTER
    args = parse_args()
    config = json.loads(args.config.read_text())
    for name in ("steps", "train_scenes", "validation_scenes"):
        value = getattr(args, name)
        if value is not None:
            config[name] = value
    if args.background_opacity_multiplier is not None:
        config["background_opacity_multiplier"] = args.background_opacity_multiplier
    if args.object_opacity_multiplier is not None:
        config["object_opacity_multiplier"] = args.object_opacity_multiplier
    if args.object_scale_cap_ratio is not None:
        config["object_scale_cap_ratio"] = args.object_scale_cap_ratio
    if args.object_silhouette_power is not None:
        config["object_silhouette_power"] = args.object_silhouette_power
    if args.object_silhouette_margin_px is not None:
        config["object_silhouette_margin_px"] = args.object_silhouette_margin_px
    if args.object_footprint_sigma is not None:
        config["object_footprint_sigma"] = args.object_footprint_sigma
    if args.foreground_quantile is not None:
        config["foreground_quantile"] = args.foreground_quantile
    if args.background_opacity_k_power is not None:
        config["background_opacity_k_power"] = args.background_opacity_k_power
    if args.extra_target_dssim_weight is not None:
        config["extra_target_dssim_weight"] = args.extra_target_dssim_weight
    if args.condition_dssim_weight is not None:
        config["condition_dssim_weight"] = args.condition_dssim_weight
    if args.condition_distill_weight is not None:
        config["condition_distill_weight"] = args.condition_distill_weight
    if args.coverage_weight_multiplier is not None:
        config["coverage_weight_multiplier"] = args.coverage_weight_multiplier
    if args.opacity_sparsity_weight is not None:
        config["opacity_sparsity_weight"] = args.opacity_sparsity_weight
    if args.active_support_weight is not None:
        config["active_support_weight"] = args.active_support_weight
    if args.complement_rank_weight is not None:
        config["complement_rank_weight"] = args.complement_rank_weight
    if args.opacity_gate_gradient_floor is not None:
        config["opacity_gate_gradient_floor"] = args.opacity_gate_gradient_floor
    if args.teacher_object_weight is not None:
        config["teacher_object_weight"] = args.teacher_object_weight
    if args.teacher_3d_complement_weight is not None:
        config["teacher_3d_complement_weight"] = args.teacher_3d_complement_weight
    if args.teacher_3d_coverage_only:
        config["teacher_3d_coverage_only"] = True
    if args.teacher_geometry_only:
        config["teacher_geometry_only"] = True
    if args.smoke_only:
        config.update({"steps": 1, "train_scenes": 1, "validation_scenes": 1})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.uco3d_protocol_dir is not None:
        if args.uco3d_root is None:
            raise ValueError("--uco3d-root is required with --uco3d-protocol-dir")
        protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    else:
        protocol = json.loads(args.protocol.read_text())
    if bool(config.get("require_uco3d_protocol", False)):
        if protocol.get("source") != "uco3d_vggt360_v1":
            raise RuntimeError(
                "This config requires the frozen uCO3D protocol; pass both "
                "--uco3d-root and --uco3d-protocol-dir. Refusing the default "
                "geodiff_sparse_full fallback."
            )
        required_train = int(config["train_scenes"])
        required_validation = int(config["validation_scenes"])
        if len(protocol.get("train_scenes", [])) < required_train:
            raise RuntimeError(
                f"uCO3D train manifest has fewer than {required_train} records"
            )
        if len(protocol.get("validation_scenes", [])) < required_validation:
            raise RuntimeError(
                "uCO3D validation manifest has fewer than "
                f"{required_validation} records"
            )
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")
    train_records = balanced_validation_records(protocol["train_scenes"], int(config["train_scenes"]))
    validation_records = balanced_validation_records(
        protocol["validation_scenes"], int(config["validation_scenes"])
    )
    if protocol.get("source") == "uco3d_vggt360_v1":
        UCO3D_ADAPTER = UCO3DRealKAdapter(
            args.uco3d_root,
            train_records + validation_records,
            image_size=518,
            load_teacher_gaussians=(
                float(config.get("teacher_object_weight", 0.0)) > 0.0
                or float(config.get("teacher_3d_complement_weight", 0.0)) > 0.0
                or float(config.get("teacher_ordered_multisurface_weight", 0.0)) > 0.0
                or float(config.get("teacher_ray_distillation_weight", 0.0)) > 0.0
                or float(config.get("teacher_latent_distillation_weight", 0.0)) > 0.0
                or float(config.get("teacher_directional_distillation_weight", 0.0)) > 0.0
                or float(config.get("teacher_directional_forced_object_loss_weight", 0.0)) > 0.0
            ),
        )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model, field, warm_start = load_model_and_field(args, config, device)
    if bool(config.get("freeze_base_field", False)):
        train_split_head = bool(config.get("train_split_head", True))
        train_child_visibility_power = bool(
            config.get("train_child_visibility_power", True)
        )
        train_anchor_radius_head = bool(
            config.get("train_anchor_radius_head", True)
        )
        train_independent_proposal_head = bool(
            config.get("train_independent_proposal_head", True)
        )
        for name, parameter in field.named_parameters():
            parameter.requires_grad_(
                (train_split_head and name.startswith("split_head."))
                or name.startswith("opacity_gain_head.")
                or (
                    train_anchor_radius_head
                    and name.startswith("anchor_radius_head.")
                )
                or name == "anchor_k_log_scale"
                or (
                    train_independent_proposal_head
                    and name.startswith("independent_proposal_head.")
                )
                or (
                    train_child_visibility_power
                    and name == "child_visibility_log_power"
                )
                or name.startswith("generative_")
                or name.startswith("joint_view_gauge_head.")
                or name.startswith("joint_patch_depth_head.")
            )
    trainable_parameters = [parameter for parameter in field.parameters() if parameter.requires_grad]
    if not trainable_parameters:
        raise RuntimeError("no trainable field parameters remain after freeze policy")
    base_learning_rate = float(config["learning_rate"])
    visibility_power_parameters = [
        parameter
        for name, parameter in field.named_parameters()
        if name == "child_visibility_log_power" and parameter.requires_grad
    ]
    ordinary_parameters = [
        parameter
        for name, parameter in field.named_parameters()
        if name != "child_visibility_log_power" and parameter.requires_grad
    ]
    optimizer_groups = []
    if ordinary_parameters:
        optimizer_groups.append(
            {"params": ordinary_parameters, "lr": base_learning_rate}
        )
    if visibility_power_parameters:
        optimizer_groups.append(
            {
                "params": visibility_power_parameters,
                "lr": float(
                    config.get("child_visibility_learning_rate", base_learning_rate)
                ),
            }
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        lr=base_learning_rate,
        weight_decay=0.01,
    )
    start_step = 0
    trace = []
    if args.resume_checkpoint is not None:
        resume = torch.load(args.resume_checkpoint, map_location="cpu")
        if "optimizer" not in resume or "step" not in resume:
            raise RuntimeError(
                "--resume-checkpoint requires an in-progress checkpoint with "
                "optimizer and step"
            )
        optimizer.load_state_dict(resume["optimizer"])
        start_step = int(resume["step"])
        trace = list(resume.get("trace", []))
        if len(trace) != start_step:
            raise RuntimeError(
                f"resume trace length {len(trace)} does not match step {start_step}"
            )
    counts = [int(value) for value in config["condition_counts"]]
    started = time.perf_counter()
    size = int(config["render_size"])
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(start_step, int(config["steps"])):
        record = train_records[step % len(train_records)]
        k = counts[step % len(counts)]
        policy = "distributed" if (step // len(counts)) % 2 == 0 else "clustered"
        sample = load_sample(record, protocol, step, k, config, policy)
        prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
        posterior_tokens = None
        force_prior = False
        if int(config.get("generative_latent_dim", 0)) > 0:
            _, posterior_tokens = forward_real_k(
                model, sample["target_gt"], device, dtype
            )
            force_prior = random.random() < float(
                config.get("generative_prior_replay_probability", 0.25)
            )
        completion, missing, foreground, frame, raw_completion = decode_field(
            field,
            prediction,
            tokens,
            sample,
            config,
            posterior_tokens=posterior_tokens,
            sample_latent=True,
            force_prior=force_prior,
        )
        target_extrinsics, target_intrinsics, alignment, similarity = align_dataset_cameras(
            prediction,
            sample,
            frame,
            device,
            return_similarity=True,
            mode=str(config.get("camera_alignment_mode", "legacy")),
        )
        _, values = render_external(
            prediction, sample, completion, target_extrinsics, target_intrinsics, size
        )
        complement_rank_loss = target_extrinsics.new_zeros(())
        needs_baseline = (
            float(config.get("complement_rank_weight", 0.0)) > 0.0
            or float(config.get("teacher_object_weight", 0.0)) > 0.0
        )
        if needs_baseline:
            with torch.no_grad():
                _, baseline_values = render_external(
                    prediction, sample, None, target_extrinsics, target_intrinsics, size
                )
        target_loss = torch.stack([value[0] for value in values]).mean()
        object_loss = torch.stack([value[1] for value in values]).mean()
        resized_targets = F.interpolate(
            sample["target_gt"].float().to(device),
            (size, size), mode="bilinear", align_corners=False, antialias=True,
        )
        resized_target_valid = F.interpolate(
            sample["target_valid"][:, None].float().to(device),
            (size, size), mode="nearest",
        )[:, 0]
        if float(config.get("complement_rank_weight", 0.0)) > 0.0:
            valid_targets = F.interpolate(
                sample["target_valid"][:, None].float().to(device),
                (size, size), mode="nearest",
            )[:, 0]
            rank_terms = []
            for index, (candidate_value, baseline_value) in enumerate(
                zip(values, baseline_values)
            ):
                target = resized_targets[index]
                candidate_error = (candidate_value[2] - target).abs().mean(0)
                baseline_error = (baseline_value[2] - target).abs().mean(0).detach()
                valid = valid_targets[index]
                # Continuous baseline-error weighting focuses the constraint
                # on the visibility complement without an oracle proposal mask.
                normalizer = (
                    (baseline_error * valid).sum() / valid.sum().clamp_min(1.0)
                ).clamp_min(1e-4)
                weight = (baseline_error / normalizer).clamp(0.0, 4.0) * valid
                rank_terms.append(
                    (
                        F.relu(candidate_error - baseline_error + 0.01) * weight
                    ).sum() / weight.sum().clamp_min(1.0)
                )
            complement_rank_loss = torch.stack(rank_terms).mean()
        teacher_object_loss = target_extrinsics.new_zeros(())
        if float(config.get("teacher_object_weight", 0.0)) > 0.0:
            if "teacher_object_gaussians" not in sample:
                raise RuntimeError("teacher_object_weight requires uCO3D Gaussian teachers")
            object_branch = select_branch(completion, 0)
            scaled_intrinsics = scale_intrinsics(target_intrinsics, size)
            bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
            object_masks = F.interpolate(
                sample["target_mask"][:, None].float().to(device),
                (size, size), mode="nearest",
            )[:, 0]
            teacher_terms = []
            for slot, camera in enumerate(sample["target_uco3d_cameras"]):
                candidate_rgb, candidate_alpha = rasterize(
                    object_branch,
                    target_extrinsics[slot],
                    scaled_intrinsics[slot],
                    bottom,
                    size,
                )
                with torch.no_grad():
                    teacher_rgb, teacher_alpha, _ = render_splats(
                        cameras=camera,
                        splats=sample["teacher_object_gaussians"],
                        render_size=(size, size),
                        device=str(device),
                        near_plane=0.01,
                    )
                    teacher_rgb = teacher_rgb[0].permute(2, 0, 1).clamp(0.0, 1.0)
                    teacher_alpha = teacher_alpha[0].squeeze(-1).clamp(0.0, 1.0)
                    baseline_alpha = baseline_values[slot][3].detach().clamp(0.0, 1.0)
                    missing_object = (
                        teacher_alpha * object_masks[slot] * (1.0 - baseline_alpha)
                    )
                pixels = missing_object.sum().clamp_min(1.0)
                color_term = (
                    (candidate_rgb - teacher_rgb).abs().mean(0) * missing_object
                ).sum() / pixels
                alpha_term = (
                    (candidate_alpha - teacher_alpha).abs() * missing_object
                ).sum() / pixels
                if bool(config.get("teacher_geometry_only", False)):
                    teacher_terms.append(alpha_term)
                else:
                    teacher_terms.append(color_term + 0.25 * alpha_term)
            teacher_object_loss = torch.stack(teacher_terms).mean()
        teacher_3d_complement_loss = target_extrinsics.new_zeros(())
        teacher_3d_metrics = {
            "teacher_3d_complement_count": 0.0,
            "teacher_3d_sampled_count": 0.0,
            "teacher_3d_condition_visible": 0.0,
            "teacher_3d_target_visible": 0.0,
            "teacher_3d_position_loss": 0.0,
            "teacher_3d_scale_loss": 0.0,
            "teacher_3d_opacity_loss": 0.0,
            "teacher_3d_coverage_only": float(
                bool(config.get("teacher_3d_coverage_only", False))
            ),
            "teacher_3d_alignment_iou": 0.0,
            "teacher_3d_empty_view_rate": 0.0,
            "teacher_3d_skipped": 0.0,
        }
        if float(config.get("teacher_3d_complement_weight", 0.0)) > 0.0:
            required = (
                "teacher_object_gaussians",
                "condition_uco3d_cameras",
                "target_uco3d_cameras",
            )
            if any(name not in sample for name in required):
                raise RuntimeError(
                    "teacher_3d_complement_weight requires uCO3D teacher and cameras"
                )
            teacher_3d_complement_loss, teacher_3d_metrics = complement_set_loss(
                raw_completion=raw_completion,
                frame=frame,
                teacher_splats=sample["teacher_object_gaussians"],
                condition_cameras=sample["condition_uco3d_cameras"],
                target_cameras=sample["target_uco3d_cameras"],
                target_masks=sample["target_mask"],
                similarity=similarity,
                render_size=size,
                maximum_targets=int(config["object_query_count"]),
                device=device,
                coverage_only=bool(config.get("teacher_3d_coverage_only", False)),
            )
        teacher_ordered_loss = target_extrinsics.new_zeros(())
        teacher_ordered_metrics = {
            "teacher_ordered_complement_count": 0.0,
            "teacher_ordered_sampled_count": 0.0,
            "teacher_ordered_occupied_directions": 0.0,
            "teacher_ordered_occupied_slots": 0.0,
            "teacher_ordered_angular_mean_deg": 0.0,
            "teacher_ordered_angular_p95_deg": 0.0,
            "teacher_ordered_occupancy_loss": 0.0,
            "teacher_ordered_position_loss": 0.0,
            "teacher_ordered_radius_loss": 0.0,
            "teacher_ordered_scale_loss": 0.0,
            "teacher_ordered_alignment_iou": 0.0,
            "teacher_ordered_centre_alignment_error": 0.0,
            "teacher_ordered_rotation_alignment_deg": 0.0,
            "teacher_ordered_alignment_guard_failed": 0.0,
            "teacher_ordered_empty_view_rate": 0.0,
            "teacher_ordered_skipped": 0.0,
        }
        if float(config.get("teacher_ordered_multisurface_weight", 0.0)) > 0.0:
            required = (
                "teacher_object_gaussians",
                "condition_uco3d_cameras",
                "target_uco3d_cameras",
            )
            if any(name not in sample for name in required):
                raise RuntimeError(
                    "teacher_ordered_multisurface_weight requires uCO3D teacher and cameras"
                )
            teacher_ordered_loss, teacher_ordered_metrics = ordered_multisurface_loss(
                raw_completion=raw_completion,
                frame=frame,
                directions=field.object_directions,
                slots=int(config.get("independent_directional_slots", 0)),
                teacher_splats=sample["teacher_object_gaussians"],
                condition_cameras=sample["condition_uco3d_cameras"],
                target_cameras=sample["target_uco3d_cameras"],
                target_masks=sample["target_mask"],
                similarity=similarity,
                alignment_metrics=alignment,
                render_size=size,
                maximum_teacher_points=int(
                    config.get("teacher_ordered_maximum_points", 65536)
                ),
                device=device,
                minimum_log_gap=float(
                    config.get("teacher_ordered_minimum_log_gap", 0.10)
                ),
                maximum_centre_alignment_error=float(
                    config.get("teacher_ordered_maximum_centre_alignment_error", 0.5)
                ),
                maximum_rotation_alignment_degrees=float(
                    config.get("teacher_ordered_maximum_rotation_alignment_degrees", 25.0)
                ),
                occupancy_weight=float(
                    config.get("teacher_ordered_occupancy_weight", 1.0)
                ),
                position_weight=float(
                    config.get("teacher_ordered_position_weight", 1.0)
                ),
                radius_weight=float(
                    config.get("teacher_ordered_radius_weight", 1.0)
                ),
                scale_weight=float(
                    config.get("teacher_ordered_scale_weight", 0.05)
                ),
            )
        teacher_latent_loss = target_extrinsics.new_zeros(())
        teacher_latent_forced_object_loss = target_extrinsics.new_zeros(())
        teacher_directional_loss = target_extrinsics.new_zeros(())
        teacher_latent_metrics = {
            "teacher_latent_complement_count": 0.0,
            "teacher_latent_sampled_count": 0.0,
            "teacher_latent_occupied_bins": 0.0,
            "teacher_latent_mass_mean": 0.0,
            "teacher_latent_radius_mean": 0.0,
            "teacher_latent_alignment_iou": 0.0,
            "teacher_latent_prior_loss": 0.0,
            "teacher_latent_posterior_loss": 0.0,
            "teacher_latent_skipped": 0.0,
            "teacher_latent_available": 0.0,
            "teacher_descriptor_dim": float(
                config.get(
                    "teacher_geometry_descriptor_dim",
                    config.get("generative_latent_dim", 0),
                )
            ),
            "teacher_encoded_latent_abs_mean": 0.0,
            "teacher_directional_distillation_loss": 0.0,
            "teacher_directional_occupancy_loss": 0.0,
            "teacher_directional_radius_loss": 0.0,
            "teacher_directional_predicted_occupancy": 0.0,
            "teacher_directional_target_occupancy": 0.0,
        }
        teacher_latent_weight = float(
            config.get("teacher_latent_distillation_weight", 0.0)
        )
        teacher_directional_weight = float(
            config.get("teacher_directional_distillation_weight", 0.0)
        )
        teacher_latent_forced_weight = float(
            config.get("teacher_latent_forced_object_loss_weight", 0.0)
        )
        teacher_directional_forced_weight = float(
            config.get("teacher_directional_forced_object_loss_weight", 0.0)
        )
        if (
            teacher_latent_weight > 0.0
            or teacher_directional_weight > 0.0
            or teacher_latent_forced_weight > 0.0
            or teacher_directional_forced_weight > 0.0
        ):
            required = (
                "condition_uco3d_cameras",
                "target_uco3d_cameras",
            )
            if any(name not in sample for name in required):
                raise RuntimeError(
                    "Teacher geometry distillation requires uCO3D cameras"
                )
            if teacher_latent_weight > 0.0 and "generative_prior_mu" not in raw_completion:
                raise RuntimeError(
                    "Teacher latent distillation requires generative_latent_dim > 0"
                )
            if teacher_directional_weight > 0.0 and "generative_directional_prior" not in raw_completion:
                raise RuntimeError(
                    "Teacher directional distillation requires "
                    "generative_directional_geometry=true"
                )
            prior_mu = raw_completion.get(
                "generative_prior_mu", target_extrinsics.new_zeros(1)
            )
            posterior_mu = raw_completion.get(
                "generative_posterior_mu", target_extrinsics.new_zeros(1)
            )
            if "teacher_object_gaussians" not in sample:
                teacher_latent_metrics["teacher_latent_skipped"] = 1.0
                prior_loss = prior_mu.sum() * 0.0
                posterior_loss = posterior_mu.sum() * 0.0
            else:
                descriptor_dim = int(
                    config.get(
                        "teacher_geometry_descriptor_dim",
                        config.get("generative_latent_dim", 0),
                    )
                )
                descriptor, teacher_latent_metrics = teacher_latent_descriptor(
                    teacher_splats=sample["teacher_object_gaussians"],
                    condition_cameras=sample["condition_uco3d_cameras"],
                    target_cameras=sample["target_uco3d_cameras"],
                    target_masks=sample["target_mask"],
                    frame=frame,
                    similarity=similarity,
                    alignment_metrics=alignment,
                    canonical_directions=field.object_directions,
                    latent_dim=descriptor_dim,
                    render_size=size,
                    maximum_teacher_points=int(
                        config.get("teacher_latent_maximum_points", 65536)
                    ),
                    device=device,
                    maximum_centre_alignment_error=float(
                        config.get("teacher_latent_maximum_centre_alignment_error", 0.5)
                    ),
                    maximum_rotation_alignment_degrees=float(
                        config.get("teacher_latent_maximum_rotation_alignment_degrees", 25.0)
                    ),
                )
                teacher_latent = field.encode_teacher_geometry(descriptor)
                teacher_directional_target = expand_teacher_directional_descriptor(
                    descriptor,
                    field.object_directions,
                )
                teacher_latent_metrics["teacher_latent_available"] = 1.0
                teacher_latent_metrics["teacher_descriptor_dim"] = float(
                    descriptor_dim
                )
                teacher_latent_metrics["teacher_encoded_latent_abs_mean"] = float(
                    teacher_latent.detach().abs().mean()
                )
                if float(teacher_latent_metrics["teacher_latent_skipped"]) < 0.5:
                    if teacher_latent_weight > 0.0:
                        prior_loss = F.smooth_l1_loss(prior_mu, teacher_latent)
                        posterior_loss = F.smooth_l1_loss(posterior_mu, teacher_latent)
                        teacher_latent_loss = prior_loss + float(
                            config.get("teacher_latent_posterior_weight", 0.25)
                        ) * posterior_loss
                    else:
                        prior_loss = teacher_latent.sum() * 0.0
                        posterior_loss = teacher_latent.sum() * 0.0
                    if teacher_directional_weight > 0.0:
                        directional_prior = raw_completion[
                            "generative_directional_prior"
                        ]
                        occupancy_loss = F.binary_cross_entropy(
                            directional_prior[:, 0].clamp(1e-5, 1.0 - 1e-5),
                            teacher_directional_target[:, 0],
                        )
                        radius_loss = F.smooth_l1_loss(
                            directional_prior[:, 1],
                            teacher_directional_target[:, 1],
                        )
                        teacher_directional_loss = occupancy_loss + float(
                            config.get("teacher_directional_radius_weight", 0.25)
                        ) * radius_loss
                        teacher_latent_metrics.update({
                            "teacher_directional_distillation_loss": float(
                                teacher_directional_loss.detach()
                            ),
                            "teacher_directional_occupancy_loss": float(
                                occupancy_loss.detach()
                            ),
                            "teacher_directional_radius_loss": float(
                                radius_loss.detach()
                            ),
                            "teacher_directional_predicted_occupancy": float(
                                directional_prior[:, 0].detach().mean()
                            ),
                            "teacher_directional_target_occupancy": float(
                                teacher_directional_target[:, 0].mean()
                            ),
                        })
                    if (
                        teacher_latent_forced_weight > 0.0
                        or teacher_directional_forced_weight > 0.0
                    ):
                        forced_completion, _, _, _, _ = decode_field(
                            field,
                            prediction,
                            tokens,
                            sample,
                            config,
                            posterior_tokens=None,
                            sample_latent=False,
                            force_prior=True,
                            latent_override=(
                                teacher_latent
                                if teacher_latent_forced_weight > 0.0
                                else None
                            ),
                            directional_geometry_override=(
                                teacher_directional_target
                                if teacher_directional_forced_weight > 0.0
                                else None
                            ),
                        )
                        _, forced_values = render_external(
                            prediction,
                            sample,
                            forced_completion,
                            target_extrinsics,
                            target_intrinsics,
                            size,
                        )
                        teacher_latent_forced_object_loss = torch.stack(
                            [value[1] for value in forced_values]
                        ).mean()
                else:
                    prior_loss = prior_mu.sum() * 0.0
                    posterior_loss = posterior_mu.sum() * 0.0
            teacher_latent_metrics.update({
                "teacher_latent_prior_loss": float(prior_loss.detach()),
                "teacher_latent_posterior_loss": float(posterior_loss.detach()),
            })
        teacher_ray_loss = target_extrinsics.new_zeros(())
        teacher_ray_metrics = {
            "teacher_ray_complement_count": 0.0,
            "teacher_ray_sampled_count": 0.0,
            "teacher_ray_support_pixels": 0.0,
            "teacher_ray_alpha_loss": 0.0,
            "teacher_ray_depth_loss": 0.0,
            "teacher_ray_student_coverage": 0.0,
            "teacher_ray_alignment_iou": 0.0,
            "teacher_ray_skipped": 0.0,
        }
        if float(config.get("teacher_ray_distillation_weight", 0.0)) > 0.0:
            required = (
                "teacher_object_gaussians",
                "condition_uco3d_cameras",
                "target_uco3d_cameras",
            )
            if any(name not in sample for name in required):
                raise RuntimeError(
                    "teacher_ray_distillation_weight requires uCO3D teacher and cameras"
                )
            teacher_ray_loss, teacher_ray_metrics = teacher_ray_distillation_loss(
                completion=completion,
                teacher_splats=sample["teacher_object_gaussians"],
                condition_cameras=sample["condition_uco3d_cameras"],
                target_cameras=sample["target_uco3d_cameras"],
                target_masks=sample["target_mask"],
                target_valid=sample["target_valid"],
                target_extrinsics=target_extrinsics,
                target_intrinsics=target_intrinsics,
                similarity=similarity,
                alignment_metrics=alignment,
                render_size=size,
                maximum_teacher_points=int(
                    config.get("teacher_ray_maximum_points", 65536)
                ),
                device=device,
                maximum_centre_alignment_error=float(
                    config.get("teacher_ray_maximum_centre_alignment_error", 0.5)
                ),
                maximum_rotation_alignment_degrees=float(
                    config.get("teacher_ray_maximum_rotation_alignment_degrees", 25.0)
                ),
                alpha_weight=float(config.get("teacher_ray_alpha_weight", 0.25)),
                depth_weight=float(config.get("teacher_ray_depth_weight", 1.0)),
            )
        target_dssim = torch.stack([
            valid_image_dssim(
                value[2], resized_targets[index], resized_target_valid[index]
            )
            for index, value in enumerate(values)
        ]).mean()
        background_loss, background_alpha, background_black = background_image_terms(
            values, sample, size
        )
        object_coverage, object_leakage = object_branch_regularizers(
            completion, sample, target_extrinsics, target_intrinsics, size
        )
        background_coverage, background_object_leakage = background_branch_regularizers(
            completion, sample, target_extrinsics, target_intrinsics, size
        )
        object_selector = completion["branch_id"] == 0
        background_selector = completion["branch_id"] == 1
        object_active_opacity = completion["opacity"][object_selector].mean()
        background_active_opacity = completion["opacity"][background_selector].mean()
        child_selector = completion.get(
            "is_child",
            torch.zeros_like(completion["branch_id"], dtype=torch.bool),
        )
        child_active_opacity = (
            completion["opacity"][child_selector].mean()
            if child_selector.any()
            else completion["opacity"].new_zeros(())
        )
        child_split_score = (
            completion["split_score"][child_selector].mean()
            if child_selector.any() and "split_score" in completion
            else completion["opacity"].new_zeros(())
        )
        independent_selector = completion.get(
            "is_independent",
            torch.zeros_like(completion["branch_id"], dtype=torch.bool),
        )
        independent_active_opacity = (
            completion["opacity"][independent_selector].mean()
            if independent_selector.any()
            else completion["opacity"].new_zeros(())
        )
        independent_occupancy = (
            completion["proposal_occupancy"][independent_selector].mean()
            if independent_selector.any() and "proposal_occupancy" in completion
            else completion["opacity"].new_zeros(())
        )
        proposal_radius_ratio = completion.get(
            "proposal_radius_ratio", completion["opacity"].new_zeros(())
        )
        proposal_radial_prior = raw_completion.get(
            "proposal_radial_prior", completion["opacity"].new_zeros(())
        )
        adaptive_opacity_gain = (
            completion["opacity_gain"].mean()
            if "opacity_gain" in completion
            else completion["opacity"].new_ones(())
        )
        child_visibility_power = completion.get(
            "child_visibility_power", completion["opacity"].new_ones(())
        )
        child_anchor_radius_ratio = completion.get(
            "child_anchor_radius_ratio", completion["opacity"].new_zeros(())
        )
        anchor_k_scale = completion.get(
            "anchor_k_scale", completion["opacity"].new_ones(())
        )
        density_selector = completion.get(
            "is_density_child",
            torch.zeros_like(completion["branch_id"], dtype=torch.bool),
        )
        density_active_opacity = (
            completion["opacity"][density_selector].mean()
            if density_selector.any()
            else completion["opacity"].new_zeros(())
        )
        density_growth_score = (
            completion["density_growth_score"][density_selector].mean()
            if density_selector.any() and "density_growth_score" in completion
            else completion["opacity"].new_zeros(())
        )
        generative_latent_kl = raw_completion.get(
            "generative_latent_kl", completion["opacity"].new_zeros(())
        )
        generative_kl_penalty = torch.clamp_min(
            generative_latent_kl,
            float(config.get("generative_latent_free_bits", 0.0)),
        )
        with torch.no_grad():
            base_condition = render_condition_rgb(prediction, sample, None, size, max_views=2)
        candidate_condition = render_condition_rgb(prediction, sample, completion, size, max_views=2)
        condition_valid = F.interpolate(
            sample["valid"][: len(candidate_condition), None].float().to(device),
            (size, size), mode="nearest",
        )[:, 0]
        condition_distill = torch.stack([
            valid_image_l1(candidate, baseline, condition_valid[index])
            for index, (candidate, baseline) in enumerate(
                zip(candidate_condition, base_condition)
            )
        ]).mean()
        condition_dssim = torch.stack([
            valid_image_dssim(candidate, baseline, condition_valid[index])
            for index, (candidate, baseline) in enumerate(
                zip(candidate_condition, base_condition)
            )
        ]).mean()
        teacher_ordered_weight_end = float(
            config.get("teacher_ordered_multisurface_weight", 0.0)
        )
        teacher_ordered_weight_start = float(
            config.get(
                "teacher_ordered_weight_start", teacher_ordered_weight_end
            )
        )
        teacher_ordered_warmup_steps = int(
            config.get("teacher_ordered_warmup_steps", 0)
        )
        teacher_ordered_progress = (
            min(1.0, float(step + 1) / teacher_ordered_warmup_steps)
            if teacher_ordered_warmup_steps > 0
            else 1.0
        )
        teacher_ordered_effective_weight = (
            teacher_ordered_weight_start
            + teacher_ordered_progress
            * (teacher_ordered_weight_end - teacher_ordered_weight_start)
        )
        teacher_ray_weight_end = float(
            config.get("teacher_ray_distillation_weight", 0.0)
        )
        teacher_ray_weight_start = float(
            config.get("teacher_ray_weight_start", teacher_ray_weight_end)
        )
        teacher_ray_warmup_steps = int(
            config.get("teacher_ray_warmup_steps", 0)
        )
        teacher_ray_progress = (
            min(1.0, float(step + 1) / teacher_ray_warmup_steps)
            if teacher_ray_warmup_steps > 0
            else 1.0
        )
        teacher_ray_effective_weight = (
            teacher_ray_weight_start
            + teacher_ray_progress
            * (teacher_ray_weight_end - teacher_ray_weight_start)
        )
        teacher_geometry_pretrain_steps = int(
            config.get("teacher_geometry_pretrain_steps", 0)
        )
        teacher_geometry_pretrain_active = (
            teacher_geometry_pretrain_steps > 0
            and step < teacher_geometry_pretrain_steps
        )
        if teacher_geometry_pretrain_active:
            # A geometry-first phase prevents the Teacher signal from being
            # projected away before the completion branch has learned a
            # meaningful 3D support.  Keep a small amount of the real-image
            # objective for colour/input anchoring, but let the ray-consistent
            # Teacher depth/alpha term dominate this short phase.
            base_effective_weight = float(
                config.get("teacher_geometry_pretrain_base_weight", 0.1)
            )
            teacher_ray_effective_weight = float(
                config.get(
                    "teacher_geometry_pretrain_ray_weight",
                    teacher_ray_effective_weight,
                )
            )
            teacher_training_phase = "geometry_pretrain"
        else:
            base_effective_weight = 1.0
            teacher_training_phase = "rgb_finetune"
        base_loss = (
            target_loss
            + float(config.get("extra_target_dssim_weight", 0.0)) * target_dssim
            + float(config["object_loss_weight"]) * object_loss
            + float(config["background_loss_weight"]) * background_loss.mean()
            + float(config["condition_distill_weight"]) * condition_distill
            + float(config.get("condition_dssim_weight", 0.0)) * condition_dssim
            + float(config.get("coverage_weight_multiplier", 1.0))
            * float(config["object_coverage_weight"])
            * F.relu(0.06 - object_coverage).mean()
            + float(config["object_leakage_weight"]) * F.relu(object_leakage - 0.01).mean()
            + float(config.get("coverage_weight_multiplier", 1.0))
            * float(config["background_coverage_weight"])
            * (1.0 - background_coverage).mean()
            + float(config["background_object_leakage_weight"]) * background_object_leakage.mean()
            + float(config.get("opacity_sparsity_weight", 0.0002))
            * completion["opacity"].mean()
            + float(config.get("active_support_weight", 0.0))
            * (
                F.relu(0.01 - object_active_opacity)
                + F.relu(0.001 - background_active_opacity)
            )
            + float(config.get("complement_rank_weight", 0.0))
            * complement_rank_loss
            + float(config.get("teacher_object_weight", 0.0))
            * teacher_object_loss
            + float(config.get("teacher_3d_complement_weight", 0.0))
            * teacher_3d_complement_loss
            + float(config.get("teacher_latent_distillation_weight", 0.0))
            * teacher_latent_loss
            + float(config.get("teacher_latent_forced_object_loss_weight", 0.0))
            * teacher_latent_forced_object_loss
            + float(config.get("teacher_directional_distillation_weight", 0.0))
            * teacher_directional_loss
            + float(config.get("teacher_directional_forced_object_loss_weight", 0.0))
            * teacher_latent_forced_object_loss
            + float(config.get("generative_latent_kl_weight", 0.0))
            * generative_kl_penalty
            + float(config.get("proposal_radial_prior_weight", 0.0))
            * proposal_radial_prior
        )
        teacher_ordered_term = (
            teacher_ordered_effective_weight * teacher_ordered_loss
        )
        teacher_ray_term = teacher_ray_effective_weight * teacher_ray_loss
        teacher_auxiliary_term = teacher_ordered_term + teacher_ray_term
        effective_base_loss = base_effective_weight * base_loss
        loss = effective_base_loss + teacher_auxiliary_term
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {float(loss)}")
        optimizer.zero_grad(set_to_none=True)
        teacher_gradient_cosine = 0.0
        teacher_gradient_scale = 1.0
        teacher_gradient_norm = 0.0
        base_gradient_norm = 0.0
        conflict_aware_teacher = bool(
            config.get("teacher_ordered_conflict_aware", False)
        )
        if (
            teacher_geometry_pretrain_active
            and not bool(
                config.get(
                    "teacher_geometry_pretrain_conflict_aware", False
                )
            )
        ):
            conflict_aware_teacher = False
        ordered_teacher_is_active = (
            teacher_ordered_effective_weight > 0.0
            and float(teacher_ordered_metrics["teacher_ordered_skipped"]) < 0.5
        )
        ray_teacher_is_active = (
            teacher_ray_effective_weight > 0.0
            and float(teacher_ray_metrics["teacher_ray_skipped"]) < 0.5
        )
        teacher_is_active = ordered_teacher_is_active or ray_teacher_is_active
        if conflict_aware_teacher and teacher_is_active:
            # Teacher geometry is auxiliary: it may add information, but it
            # must not take a first-order step against the reconstruction and
            # input-preservation objective.  Project only the conflicting
            # component away, then cap the weighted Teacher norm relative to
            # the main-task norm.  This is a global PCGrad-style projection
            # over the small trainable completion adapter.
            effective_base_loss.backward(retain_graph=True)
            base_gradients = [
                (
                    parameter.grad.detach().clone()
                    if parameter.grad is not None
                    else torch.zeros_like(parameter)
                )
                for parameter in trainable_parameters
            ]
            optimizer.zero_grad(set_to_none=True)
            teacher_auxiliary_term.backward()
            teacher_gradients = [
                (
                    parameter.grad.detach().clone()
                    if parameter.grad is not None
                    else torch.zeros_like(parameter)
                )
                for parameter in trainable_parameters
            ]
            with torch.no_grad():
                dot = sum(
                    (base * teacher).sum()
                    for base, teacher in zip(base_gradients, teacher_gradients)
                )
                base_squared = sum(base.square().sum() for base in base_gradients)
                teacher_squared = sum(
                    teacher.square().sum() for teacher in teacher_gradients
                )
                base_norm = base_squared.sqrt()
                teacher_norm = teacher_squared.sqrt()
                denominator = (base_norm * teacher_norm).clamp_min(1e-12)
                teacher_gradient_cosine = float(dot / denominator)
                projection = (
                    dot / base_squared.clamp_min(1e-12)
                    if float(dot) < 0.0
                    else dot.new_zeros(())
                )
                projected_teacher = [
                    teacher - projection * base
                    for base, teacher in zip(base_gradients, teacher_gradients)
                ]
                projected_norm = sum(
                    teacher.square().sum() for teacher in projected_teacher
                ).sqrt()
                maximum_ratio = float(
                    config.get("teacher_ordered_max_gradient_ratio", 0.25)
                )
                allowed = maximum_ratio * base_norm
                scale = torch.clamp(
                    allowed / projected_norm.clamp_min(1e-12),
                    max=1.0,
                )
                teacher_gradient_scale = float(scale)
                teacher_gradient_norm = float(teacher_norm)
                base_gradient_norm = float(base_norm)
                for parameter, base, teacher in zip(
                    trainable_parameters, base_gradients, projected_teacher
                ):
                    parameter.grad = base + scale * teacher
        else:
            loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(field.parameters(), 1.0))
        optimizer.step()
        row = {
            "step": step + 1, "scene": record["scene"], "condition_count": k,
            "loss": float(loss), "target_loss": float(target_loss),
            "target_dssim": float(target_dssim),
            "object_loss": float(object_loss), "background_loss": float(background_loss.mean()),
            "background_alpha": float(background_alpha.mean()),
            "background_black_rate": float(background_black.mean()),
            "condition_distill": float(condition_distill),
            "condition_dssim": float(condition_dssim),
            "object_coverage": float(object_coverage.mean()),
            "object_leakage": float(object_leakage.mean()),
            "background_coverage": float(background_coverage.mean()),
            "object_active_opacity": float(object_active_opacity),
            "background_active_opacity": float(background_active_opacity),
            "completion_gaussian_count": int(len(completion["xyz"])),
            "child_gaussian_count": int(child_selector.sum()),
            "child_active_opacity": float(child_active_opacity),
            "child_split_score": float(child_split_score),
            "adaptive_opacity_gain": float(adaptive_opacity_gain),
            "child_visibility_power": float(child_visibility_power),
            "child_anchor_radius_ratio": float(child_anchor_radius_ratio),
            "anchor_k_scale": float(anchor_k_scale),
            "independent_gaussian_count": int(independent_selector.sum()),
            "independent_active_opacity": float(independent_active_opacity),
            "independent_occupancy": float(independent_occupancy),
            "proposal_radius_ratio": float(proposal_radius_ratio),
            "proposal_radial_prior": float(proposal_radial_prior),
            "independent_selected_count": float(
                raw_completion.get(
                    "independent_selected_count",
                    completion["opacity"].new_tensor(float(independent_selector.sum())),
                )
            ),
            "independent_budget_utilization": float(
                raw_completion.get(
                    "independent_budget_utilization",
                    completion["opacity"].new_ones(()),
                )
            ),
            "density_child_count": int(density_selector.sum()),
            "density_active_opacity": float(density_active_opacity),
            "density_growth_score": float(density_growth_score),
            "density_selected_count": float(
                raw_completion.get(
                    "density_selected_count",
                    completion["opacity"].new_tensor(float(density_selector.sum())),
                )
            ),
            "density_budget_utilization": float(
                raw_completion.get(
                    "density_budget_utilization",
                    completion["opacity"].new_ones(()),
                )
            ),
            "generative_latent_kl": float(generative_latent_kl),
            "generative_kl_penalty": float(generative_kl_penalty),
            "generative_prior_std": float(
                raw_completion.get(
                    "generative_prior_std", completion["opacity"].new_ones(())
                )
            ),
            "generative_posterior_std": float(
                raw_completion.get(
                    "generative_posterior_std",
                    completion["opacity"].new_ones(()),
                )
            ),
            "generative_latent_abs_mean": float(
                raw_completion.get(
                    "generative_latent_abs_mean",
                    completion["opacity"].new_zeros(()),
                )
            ),
            "generative_used_posterior": float(
                raw_completion.get(
                    "generative_used_posterior",
                    completion["opacity"].new_zeros(()),
                )
            ),
            "complement_rank_loss": float(complement_rank_loss),
            "teacher_object_loss": float(teacher_object_loss),
            "teacher_3d_complement_loss": float(teacher_3d_complement_loss),
            **teacher_3d_metrics,
            "teacher_ordered_multisurface_loss": float(teacher_ordered_loss),
            "teacher_ordered_effective_weight": float(
                teacher_ordered_effective_weight
            ),
            "teacher_ordered_gradient_cosine": teacher_gradient_cosine,
            "teacher_ordered_gradient_scale": teacher_gradient_scale,
            "teacher_ordered_gradient_norm": teacher_gradient_norm,
            "base_gradient_norm": base_gradient_norm,
            **teacher_ordered_metrics,
            "teacher_ray_distillation_loss": float(teacher_ray_loss),
            "teacher_ray_effective_weight": float(teacher_ray_effective_weight),
            "teacher_base_effective_weight": float(base_effective_weight),
            "teacher_training_phase": teacher_training_phase,
            "teacher_geometry_pretrain_active": float(
                teacher_geometry_pretrain_active
            ),
            **teacher_ray_metrics,
            "teacher_latent_distillation_loss": float(teacher_latent_loss),
            "teacher_latent_forced_object_loss": float(
                teacher_latent_forced_object_loss
            ),
            "teacher_directional_distillation_loss": float(
                teacher_directional_loss
            ),
            **teacher_latent_metrics,
            "background_object_leakage": float(background_object_leakage.mean()),
            "missing_gate_object": float(missing[object_selector].mean()),
            "missing_gate_background": float(missing[background_selector].mean()),
            "foreground_mean": float(foreground.mean()), "grad_norm": grad_norm,
            "elapsed_seconds": time.perf_counter() - started, **alignment,
        }
        trace.append(row)
        print(json.dumps(row), flush=True)
        if (step + 1) % int(config["checkpoint_every"]) == 0:
            torch.save({
                "stage": "P5_visibility_complement_in_progress", "step": step + 1,
                "field": field.state_dict(), "optimizer": optimizer.state_dict(),
                "trace": trace, "config": config, "test_split_accessed": False,
            }, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        del sample, prediction, completion, loss
        torch.cuda.empty_cache()

    torch.save({
        "stage": "P5_visibility_complement", "field": field.state_dict(), "config": config,
        "real_input_only": True, "mvgen_instantiated": False,
        "oracle_proposal_mask_used": False, "test_split_accessed": False,
    }, args.output / "visibility_complement_field.pt")
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    validation = paired_evaluate(
        model, field, validation_records, protocol, config, args.output, device, dtype
    )
    summary = {
        "train_steps": len(trace), "train_scenes": len(train_records),
        "validation_scenes": len(validation_records),
        "trainable_parameters": sum(
            parameter.numel() for parameter in field.parameters() if parameter.requires_grad
        ),
        "total_field_parameters": sum(parameter.numel() for parameter in field.parameters()),
        "freeze_base_field": bool(config.get("freeze_base_field", False)),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "elapsed_seconds": time.perf_counter() - started,
        "warm_started_parameters": warm_start,
        "validation_metrics": validation["metrics"], "validation_deltas": validation["deltas"],
        "decision_rule": "scale if paired internal evidence shows any repeatable useful effect; no preset numeric threshold",
        "real_input_only": True, "mvgen_instantiated": False,
        "oracle_proposal_mask_used": False, "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
