#!/usr/bin/env python3
"""Train one final Gaussian decoder with training-only uCO3D Teachers.

The frozen VGGT-G dense prediction and the learned visibility-complement field
provide anchors.  A single shared attribute decoder emits the final visible
and missing Gaussians.  Official uCO3D Gaussians supervise only object surface
regions visible in held-out training/validation cameras but absent from the
condition cameras.  The sealed blind split is never loaded.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from gaussian_render_helpers import prepare_cameras
from teacher_3d_complement import ordered_multisurface_loss, teacher_ray_distillation_loss
from train_anisotropic_real_k import (
    align_dataset_cameras, camera_centres, dataset_cameras, forward_real_k,
)
from train_joint_gaussian_set_rectangular import (
    choose_records,
    gather_dense,
    mean,
    render_metric_rows,
    scale_intrinsics,
    select_dense_indices,
)
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from unified_gaussian_decoder import (
    GAUSSIAN_KEYS,
    UnifiedGaussianAttributeDecoder,
    gather_compact_visible_patch_features,
    identity_regularizer,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--initial-decoder", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--force-k", type=int)
    parser.add_argument("--maximum-steps", type=int)
    parser.add_argument("--selection-step-offset", type=int, default=0)
    parser.add_argument("--detect-anomaly", action="store_true")
    parser.add_argument("--skip-validation", action="store_true")
    parser.add_argument("--no-checkpoint", action="store_true")
    return parser.parse_args()


def load_experiment_config(path: Path, _seen=None) -> dict:
    """Load recursively inherited JSON configs with explicit cycle detection."""

    path = path.resolve()
    seen = set() if _seen is None else set(_seen)
    if path in seen:
        chain = " -> ".join(str(item) for item in (*seen, path))
        raise ValueError(f"cyclic base_config inheritance: {chain}")
    seen.add(path)
    payload = json.loads(path.read_text())
    base_name = payload.pop("base_config", None)
    if base_name is None:
        return payload
    base_path = Path(base_name)
    if not base_path.is_absolute():
        base_path = path.parent / base_path
    base = load_experiment_config(base_path, seen)
    base.update(payload)
    return base


def clone_dictionary(payload, detach=True):
    return {
        key: (
            value.detach().clone()
            if detach and torch.is_tensor(value)
            else value.clone() if torch.is_tensor(value) else value
        )
        for key, value in payload.items()
    }


class TrainableGeometryTokenCapture:
    """Capture final VGGT patch tokens without detaching their gradients."""

    def __init__(self):
        self.tokens = None

    def hook(self, module, inputs, output):
        result, patch_start = output
        self.tokens = result[-1][:, :, patch_start:]


def forward_trainable_real_k(model, images, device, dtype, track_gradients=True):
    capture = TrainableGeometryTokenCapture()
    handle = model.aggregator.register_forward_hook(capture.hook)
    gradient_context = torch.enable_grad() if track_gradients else torch.no_grad()
    try:
        with gradient_context, torch.autocast("cuda", dtype=dtype):
            prediction = model(images[None].to(device, non_blocking=True))
    finally:
        handle.remove()
    if capture.tokens is None:
        raise RuntimeError("VGGT final patch tokens were not captured")
    return prediction, capture.tokens.float()


def configure_trainable_vggt(model, config):
    """Unfreeze only the reconstruction path and the top VGGT blocks.

    The native VGGT camera head is optionally fine-tuned; no second camera
    estimator is introduced.  Its learning rate is kept separate and small.
    """

    model.requires_grad_(False)
    model._dense_head_frames_chunk_size = int(
        config.get("dense_head_frames_chunk_size", 0) or 0
    )
    if bool(config.get("train_dpt_feature_head", True)):
        model.dpt_feature_head.requires_grad_(True)
    if bool(config.get("train_gaussian_head", True)):
        model.gaussian_head.requires_grad_(True)
    if bool(config.get("train_camera_head", False)):
        camera_prefixes = tuple(config.get("camera_trainable_prefixes", ()))
        if camera_prefixes:
            for name, parameter in model.camera_head.named_parameters():
                if name.startswith(camera_prefixes):
                    parameter.requires_grad_(True)
        else:
            model.camera_head.requires_grad_(True)
    if bool(config.get("train_depth_head", False)):
        model.depth_head.requires_grad_(True)
    # When all dense reconstruction heads are frozen, gradients through the
    # unprojected xyz path cannot update any parameter used by the completion
    # loss.  Detaching it preserves forward values and avoids retaining a large
    # camera/depth autograd graph for wide K=8 inputs.
    if not any(
        parameter.requires_grad
        for head in (model.depth_head, model.dpt_feature_head, model.gaussian_head)
        for parameter in head.parameters()
    ):
        model._release_depth = False
    top_blocks = int(config.get("train_vggt_top_blocks", 0))
    if top_blocks > 0:
        for stack_name in ("frame_blocks", "global_blocks"):
            stack = getattr(model.aggregator, stack_name)
            for block in stack[-top_blocks:]:
                block.requires_grad_(True)
    trainable_parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )
    # A frozen VGGT must stay in eval mode.  The completion proposal field was
    # trained on deterministic pretrained VGGT features; enabling stochastic
    # train-mode layers here shifts that feature distribution even when no VGGT
    # parameter is being updated.
    model.train(trainable_parameter_count > 0)
    # Keep frozen prediction heads deterministic.
    for name in (
        "camera_head", "depth_head", "point_head", "track_head",
        "dpt_feature_head", "gaussian_head",
    ):
        head = getattr(model, name, None)
        if head is not None and not any(p.requires_grad for p in head.parameters()):
            head.eval()
    return {
        "trainable_vggt_parameters": trainable_parameter_count,
        "train_vggt_top_blocks": top_blocks,
        "trainable_camera_parameters": sum(
            parameter.numel() for parameter in model.camera_head.parameters()
            if parameter.requires_grad
        ),
        "dense_head_frames_chunk_size": model._dense_head_frames_chunk_size,
    }


def configure_trainable_completion_field(field, config):
    """Selectively train missing-structure modules while freezing the base field.

    The v12 stability run showed that updating the entire proposal field lets
    the condition-memory distribution drift and eventually destabilises the
    missing branch.  B.5 instead updates only the latent prior, directional
    surface proposals, learned occupancy and density-growth heads.  The VGGT
    memory projection/attention and the visible reconstruction remain fixed.
    """

    enabled = bool(config.get("train_completion_field", True))
    field.requires_grad_(False).eval()
    if not enabled:
        return {"trainable_field_parameters": 0, "trainable_field_prefixes": []}
    prefixes = tuple(config.get("completion_trainable_prefixes", (
        "generative_prior_head",
        "generative_latent_projection",
        "generative_directional_head",
        "generative_directional_projection",
        "independent_proposal_head",
        "generative_density_head",
    )))
    matched = []
    for name, parameter in field.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad_(True)
            matched.append(name)
    if not matched:
        raise RuntimeError(
            f"no completion-field parameters matched prefixes={prefixes}"
        )
    # There is no dropout/batch norm in these heads.  Keep the complete field
    # in deterministic eval mode so frozen feature statistics exactly match
    # the field pretraining distribution.
    field.eval()
    return {
        "trainable_field_parameters": sum(
            parameter.numel() for parameter in field.parameters()
            if parameter.requires_grad
        ),
        "trainable_field_prefixes": list(prefixes),
    }


def concatenate(left, right):
    return {key: torch.cat((left[key], right[key]), dim=0) for key in GAUSSIAN_KEYS}


def render_safe_gaussians(gaussians, detach_geometry=False):
    """Optionally route image losses through stable appearance/opacity only.

    gsplat covariance gradients can be non-finite for nearly singular splats.
    Missing-surface xyz/scale/rotation still receive the explicit Teacher ray
    and ordered-surface losses; this switch only prevents one unstable render
    from poisoning every decoder and VGGT gradient during joint warm-up.
    """

    if not detach_geometry:
        return gaussians
    result = dict(gaussians)
    for key in ("xyz", "rotation", "scale"):
        result[key] = gaussians[key].detach()
    return result


def proportional_hw(source_hw, long_side):
    source_h, source_w = int(source_hw[0]), int(source_hw[1])
    scale = float(long_side) / float(max(source_h, source_w))
    return max(1, int(round(source_h * scale))), max(1, int(round(source_w * scale)))


def visible_budget(config, k):
    """Choose a per-view visible budget while bounding total K-view memory."""

    by_k = config.get("base_budget_per_view_by_k", {})
    return int(by_k.get(str(int(k)), config["base_budget_per_view"]))


def camera_relative_supervision_loss(prediction, sample, source_hw, config):
    """Supervise VGGT's native camera head in the first-view relative gauge."""

    predicted_extrinsics, predicted_intrinsics, _ = prepare_cameras(
        prediction, source_hw, source_hw=source_hw
    )
    target_extrinsics, target_intrinsics = dataset_cameras(
        sample["condition_views"], source_hw
    )
    target_extrinsics = target_extrinsics.to(predicted_extrinsics)
    target_intrinsics = target_intrinsics.to(predicted_intrinsics)
    height, width = int(source_hw[0]), int(source_hw[1])
    normalizer = predicted_intrinsics.new_tensor(
        [width, height, width, height]
    )
    predicted_k = torch.stack((
        predicted_intrinsics[:, 0, 0], predicted_intrinsics[:, 1, 1],
        predicted_intrinsics[:, 0, 2], predicted_intrinsics[:, 1, 2],
    ), dim=-1) / normalizer
    target_k = torch.stack((
        target_intrinsics[:, 0, 0], target_intrinsics[:, 1, 1],
        target_intrinsics[:, 0, 2], target_intrinsics[:, 1, 2],
    ), dim=-1) / normalizer
    intrinsic_loss = F.smooth_l1_loss(predicted_k, target_k)

    rotation_loss = intrinsic_loss.new_zeros(())
    centre_loss = intrinsic_loss.new_zeros(())
    if len(predicted_extrinsics) > 1:
        predicted_rotation = predicted_extrinsics[:, :3, :3]
        target_rotation = target_extrinsics[:, :3, :3]
        predicted_relative = (
            predicted_rotation[1:] @ predicted_rotation[0].transpose(0, 1)
        )
        target_relative = target_rotation[1:] @ target_rotation[0].transpose(0, 1)
        delta = predicted_relative @ target_relative.transpose(1, 2)
        cosine = ((delta.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) * 0.5)
        cosine = cosine.clamp(-1.0 + 1e-6, 1.0 - 1e-6)
        # Optimise the smooth cosine surrogate.  acos has an unbounded
        # derivative near an already-correct rotation and previously caused
        # Sqrt/Acos backward NaNs in the native camera head.
        rotation_loss = (1.0 - cosine).mean()

        predicted_centres = camera_centres(predicted_extrinsics)
        target_centres = camera_centres(target_extrinsics)
        predicted_vectors = (
            (predicted_centres[1:] - predicted_centres[:1])
            @ predicted_rotation[0].transpose(0, 1)
        )
        target_vectors = (
            (target_centres[1:] - target_centres[:1])
            @ target_rotation[0].transpose(0, 1)
        )
        predicted_scale = torch.sqrt(
            predicted_vectors.square().sum(-1).mean().clamp_min(1e-8)
        )
        target_scale = torch.sqrt(
            target_vectors.square().sum(-1).mean().clamp_min(1e-8)
        )
        centre_loss = F.smooth_l1_loss(
            predicted_vectors / predicted_scale,
            target_vectors / target_scale,
        )
    total = (
        float(config.get("camera_rotation_weight", 1.0)) * rotation_loss
        + float(config.get("camera_centre_weight", 1.0)) * centre_loss
        + float(config.get("camera_intrinsic_weight", 0.25)) * intrinsic_loss
    )
    return total, {
        "camera_relative_rotation_rad": float(rotation_loss.detach()),
        "camera_relative_centre_loss": float(centre_loss.detach()),
        "camera_intrinsic_loss": float(intrinsic_loss.detach()),
    }


@torch.no_grad()
def visible_surface_ownership_gate(prediction, sample, selections, config):
    """Protect confident observed surfaces and relax only uncertain boundaries.

    A value of zero preserves the VGGT-G anchor exactly.  Low-confidence
    observations and foreground occlusion boundaries receive a small residual
    budget so the shared decoder can close seams without rewriting the input.
    """

    opacity = prediction["gaussians"]["opacity"].float()
    confidence = prediction.get("depth_conf")
    if confidence is None:
        confidence = opacity
    confidence = confidence.float()
    while confidence.ndim > 2 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    condition_count = len(selections)
    if (
        confidence.ndim >= 3
        and confidence.shape[0] == 1
        and confidence.shape[1] == condition_count
    ):
        confidence = confidence[0]
    if confidence.ndim < 2 or confidence.shape[0] != condition_count:
        raise ValueError(f"unexpected depth confidence shape {tuple(confidence.shape)}")

    height, width = [int(value) for value in sample["input"].shape[-2:]]
    masks = sample["condition_mask"].float().to(confidence.device)
    valids = sample["valid"].float().to(confidence.device)
    def normalize_view_mask(value, name):
        while value.ndim > 3:
            if value.shape[0] == 1:
                value = value[0]
            elif value.shape[1] == 1:
                value = value[:, 0]
            elif value.shape[-1] == 1:
                value = value[..., 0]
            else:
                raise ValueError(f"unexpected {name} shape {tuple(value.shape)}")
        return value
    masks = normalize_view_mask(masks, "condition mask")
    valids = normalize_view_mask(valids, "valid mask")
    if masks.shape[-2:] != (height, width):
        masks = F.interpolate(masks[:, None], (height, width), mode="nearest")[:, 0]
    if valids.shape[-2:] != (height, width):
        valids = F.interpolate(valids[:, None], (height, width), mode="nearest")[:, 0]
    dilated = F.max_pool2d(masks[:, None], 5, stride=1, padding=2)[:, 0]
    eroded = 1.0 - F.max_pool2d(1.0 - masks[:, None], 5, stride=1, padding=2)[:, 0]
    boundary = (dilated - eroded).clamp(0.0, 1.0)

    minimum = float(config.get("visible_residual_gate_min", 0.0))
    maximum = float(config.get("visible_residual_gate_max", 0.10))
    boundary_gate = float(config.get("visible_boundary_residual_gate", 0.20))
    gates = []
    confidence_values = []
    boundary_values = []
    for view, selected in enumerate(selections):
        flat_confidence = confidence[view].reshape(-1)
        flat_valid = valids[view].reshape(-1) > 0.5
        valid_confidence = flat_confidence[flat_valid]
        if valid_confidence.numel() < 2:
            normalized = flat_confidence[selected].new_ones(selected.numel())
        else:
            low = torch.quantile(valid_confidence, 0.10)
            high = torch.quantile(valid_confidence, 0.90)
            normalized = (
                (flat_confidence[selected] - low) / (high - low).clamp_min(1e-6)
            ).clamp(0.0, 1.0)
        selected_boundary = boundary[view].reshape(-1)[selected]
        gate = minimum + (1.0 - normalized) * (maximum - minimum)
        gate = torch.maximum(gate, selected_boundary * boundary_gate)
        gates.append(gate[:, None].clamp(0.0, 1.0))
        confidence_values.append(normalized)
        boundary_values.append(selected_boundary)
    gate = torch.cat(gates, dim=0)
    return gate, {
        "visible_residual_gate_mean": float(gate.mean()),
        "visible_residual_gate_max": float(gate.max()),
        "visible_normalized_confidence_mean": float(
            torch.cat(confidence_values).mean()
        ),
        "visible_boundary_fraction": float(
            (torch.cat(boundary_values) > 0.5).float().mean()
        ),
        "visible_exact_protection_fraction": float((gate <= 1e-6).float().mean()),
    }


def completion_condition_visibility_gate(
    completion, prediction, sample, frame, config, k
):
    """Keep residual Gaussians behind or outside every observed input ray.

    Exact visible-anchor preservation alone cannot stop a newly generated
    Gaussian from rendering in front of an anchor.  This gate projects every
    completion Gaussian into all condition cameras, samples the frozen VGGT
    depth/confidence and valid canvas, and suppresses splats whose *near
    extent* intersects an observed surface.  A detached sparse Top-k mask then
    makes the effective cardinality decrease with K without changing the
    fixed decoder tensor shape used for training.
    """

    xyz = completion["xyz"].float()
    opacity = completion["opacity"].float().flatten()
    scale = completion["scale"].float()
    count = int(xyz.shape[0])
    branch = completion.get("branch_id")
    if branch is None:
        branch = torch.zeros(count, device=xyz.device, dtype=torch.long)
    else:
        branch = branch.long()
    zero = opacity.sum() * 0.0
    if count == 0:
        return completion, opacity, zero, {
            "completion_visibility_gate_mean": 0.0,
            "completion_visibility_gate_min": 0.0,
            "completion_visibility_conflict_loss": 0.0,
            "completion_effective_count": 0.0,
            "completion_budget_limit": 0.0,
            "completion_budget_utilization": 0.0,
        }

    source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    extrinsics, intrinsics, _ = prepare_cameras(
        prediction, source_hw, source_hw=source_hw
    )
    extrinsics = extrinsics[:k]
    intrinsics = intrinsics[:k]
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    camera_xyz = torch.einsum("kij,nj->kni", rotation, xyz) + translation[:, None]
    z = camera_xyz[..., 2]
    safe_z = z.clamp_min(1e-4)
    u = (
        intrinsics[:, None, 0, 0] * camera_xyz[..., 0] / safe_z
        + intrinsics[:, None, 0, 2]
    )
    v = (
        intrinsics[:, None, 1, 1] * camera_xyz[..., 1] / safe_z
        + intrinsics[:, None, 1, 2]
    )

    depth = prediction["depth"][0, :k].float()
    confidence = prediction["depth_conf"][0, :k].float()
    while depth.ndim > 3 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    while confidence.ndim > 3 and confidence.shape[-1] == 1:
        confidence = confidence.squeeze(-1)
    if depth.ndim != 3 or confidence.ndim != 3:
        raise ValueError(
            "unexpected depth/confidence shapes for completion visibility: "
            f"{tuple(depth.shape)}, {tuple(confidence.shape)}"
        )
    height, width = depth.shape[-2:]
    grid = torch.stack(
        (
            2.0 * u / max(width - 1, 1) - 1.0,
            2.0 * v / max(height - 1, 1) - 1.0,
        ),
        dim=-1,
    )[:, :, None]
    sampled_depth = F.grid_sample(
        depth[:, None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )[:, 0, :, 0]
    sampled_confidence = F.grid_sample(
        confidence[:, None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )[:, 0, :, 0]

    valid = sample["valid"].float().to(xyz.device)
    while valid.ndim > 3:
        if valid.shape[0] == 1:
            valid = valid[0]
        elif valid.shape[1] == 1:
            valid = valid[:, 0]
        elif valid.shape[-1] == 1:
            valid = valid[..., 0]
        else:
            raise ValueError(f"unexpected valid-canvas shape {tuple(valid.shape)}")
    if valid.shape[-2:] != (height, width):
        valid = F.interpolate(
            valid[:, None], (height, width), mode="nearest"
        )[:, 0]
    sampled_valid = F.grid_sample(
        valid[:k, None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )[:, 0, :, 0].clamp(0.0, 1.0)

    object_support = sample["condition_mask"].float().to(xyz.device)
    while object_support.ndim > 3:
        if object_support.shape[0] == 1:
            object_support = object_support[0]
        elif object_support.shape[1] == 1:
            object_support = object_support[:, 0]
        elif object_support.shape[-1] == 1:
            object_support = object_support[..., 0]
        else:
            raise ValueError(
                f"unexpected condition-mask shape {tuple(object_support.shape)}"
            )
    if object_support.shape[-2:] != (height, width):
        object_support = F.interpolate(
            object_support[:, None], (height, width), mode="nearest"
        )[:, 0]
    silhouette_margin = int(
        config.get("completion_object_silhouette_margin_px", 2)
    )
    if silhouette_margin > 0:
        object_support = 1.0 - F.max_pool2d(
            1.0 - object_support[:, None],
            kernel_size=2 * silhouette_margin + 1,
            stride=1,
            padding=silhouette_margin,
        )[:, 0]
    sampled_object_support = F.grid_sample(
        object_support[:k, None], grid, mode="bilinear", padding_mode="zeros",
        align_corners=True,
    )[:, 0, :, 0].clamp(0.0, 1.0)

    in_bounds = (
        (z > 1e-4)
        & (grid[:, :, 0, 0].abs() <= 1.0)
        & (grid[:, :, 0, 1].abs() <= 1.0)
        & torch.isfinite(sampled_depth)
        & (sampled_depth > 1e-4)
        & (sampled_valid > 0.5)
    )
    confidence_reference = confidence.flatten(1).clamp_min(0.0)
    confidence_reference = torch.quantile(
        confidence_reference, 0.5, dim=1
    ).clamp_min(1e-6)
    confidence_floor = float(
        config.get("completion_visibility_confidence_floor", 0.90)
    )
    confidence_weight = confidence_floor + (1.0 - confidence_floor) * (
        sampled_confidence.clamp_min(0.0) / confidence_reference[:, None]
    ).clamp(0.0, 1.0).sqrt()

    # Use the near extent rather than just the centre: a large Gaussian whose
    # centre is behind a surface can still spill in front of it.
    extent_multiplier = float(
        config.get("completion_visibility_scale_extent_multiplier", 2.0)
    )
    near_z = z - extent_multiplier * scale.amax(dim=1)[None]
    tolerance = (
        float(config.get("completion_visibility_depth_tolerance", 0.01))
        * sampled_depth.abs()
        + float(config.get("completion_visibility_radius_tolerance", 0.015))
        * frame.radius
    )
    temperature = (
        float(config.get("completion_visibility_depth_temperature", 0.01))
        * sampled_depth.abs()
        + float(config.get("completion_visibility_radius_temperature", 0.01))
        * frame.radius
    ).clamp_min(1e-5)
    observed_probability = torch.sigmoid(
        (sampled_depth + tolerance - near_z) / temperature
    )
    observed_probability = (
        observed_probability * confidence_weight * in_bounds.float()
    )
    # Object-completion splats are not allowed to paint known background in
    # any input view.  They may survive inside the observed silhouette only
    # when safely behind its front surface, or outside the input frusta.
    object_candidate = (branch == 0)[None]
    known_background = (
        in_bounds & (sampled_object_support < 0.5)
    ).float()
    observed_probability = torch.where(
        object_candidate,
        torch.maximum(observed_probability, known_background),
        observed_probability,
    )
    soft_gate = (1.0 - observed_probability.amax(dim=0)).clamp(0.0, 1.0)

    # Adaptive hard support: select only candidates that are geometrically
    # missing, with separate object/background limits and progressively lower
    # budgets as the number of observed views grows.
    budget_config = config.get("completion_active_budget_by_k", {})
    selected_budget = budget_config.get(str(int(k)), budget_config.get("default", {}))
    if isinstance(selected_budget, (int, float)):
        selected_budget = {"object": int(selected_budget), "background": 0}
    role_limits = {
        0: int(selected_budget.get("object", count)),
        1: int(selected_budget.get("background", count)),
    }
    minimum_gate = float(config.get("completion_visibility_minimum_gate", 0.05))
    score = (soft_gate * opacity).detach()
    hard_gate = torch.zeros_like(soft_gate)
    total_limit = 0
    total_kept = 0
    for role, role_name in ((0, "object"), (1, "background")):
        role_indices = torch.nonzero(branch == role, as_tuple=False).flatten()
        limit = max(0, min(role_limits[role], int(role_indices.numel())))
        total_limit += limit
        if limit == 0 or role_indices.numel() == 0:
            continue
        eligible = role_indices[soft_gate[role_indices] >= minimum_gate]
        keep = min(limit, int(eligible.numel()))
        if keep:
            chosen = eligible[torch.topk(score[eligible], keep, sorted=False).indices]
            hard_gate[chosen] = 1.0
            total_kept += keep

    final_gate = soft_gate * hard_gate
    gated = dict(completion)
    gated["opacity"] = completion["opacity"] * final_gate[:, None]
    conflict_loss = (opacity * (1.0 - soft_gate)).mean()
    return gated, final_gate, conflict_loss, {
        "completion_visibility_gate_mean": float(soft_gate.detach().mean()),
        "completion_visibility_gate_min": float(soft_gate.detach().min()),
        "completion_visibility_conflict_loss": float(conflict_loss.detach()),
        "completion_effective_count": float(total_kept),
        "completion_budget_limit": float(total_limit),
        "completion_budget_utilization": float(
            total_kept / max(total_limit, 1)
        ),
        "completion_front_conflict_fraction": float(
            (soft_gate.detach() < minimum_gate).float().mean()
        ),
    }


def aggregate(rows):
    result = {}
    for k in sorted({int(row["k"]) for row in rows}):
        selected = [row for row in rows if int(row["k"]) == k]
        keys = (
            "condition_psnr_anchor", "condition_psnr_unified",
            "condition_psnr_proposal",
            "condition_ssim_anchor", "condition_ssim_unified",
            "condition_ssim_proposal",
            "condition_object_psnr_anchor", "condition_object_psnr_unified",
            "condition_object_psnr_proposal",
            "condition_object_l1_anchor", "condition_object_l1_unified",
            "condition_object_l1_proposal",
            "condition_object_alpha_anchor", "condition_object_alpha_unified",
            "condition_object_alpha_proposal",
            "target_psnr_anchor", "target_psnr_unified",
            "target_psnr_proposal",
            "target_ssim_anchor", "target_ssim_unified",
            "target_ssim_proposal",
            "target_object_psnr_anchor", "target_object_psnr_unified",
            "target_object_psnr_proposal",
            "target_object_l1_anchor", "target_object_l1_unified",
            "target_object_l1_proposal",
            "target_object_alpha_anchor", "target_object_alpha_unified",
            "target_object_alpha_proposal",
            "teacher_ray_loss", "teacher_ordered_loss",
        )
        payload = {key: mean(selected, key) for key in keys}
        payload["condition_psnr_delta"] = (
            payload["condition_psnr_unified"] - payload["condition_psnr_anchor"]
        )
        payload["target_psnr_delta"] = (
            payload["target_psnr_unified"] - payload["target_psnr_anchor"]
        )
        payload["target_object_psnr_delta"] = (
            payload["target_object_psnr_unified"]
            - payload["target_object_psnr_anchor"]
        )
        payload["condition_object_psnr_delta"] = (
            payload["condition_object_psnr_unified"]
            - payload["condition_object_psnr_anchor"]
        )
        result[f"k{k}"] = payload
    return result


def load_case_sample(adapter, record, config, step, k):
    target_views_by_k = config.get("target_views_by_k", {})
    target_count = int(
        target_views_by_k.get(str(k), config["target_views"])
    )
    return adapter.load_sample(
        record,
        step=step,
        condition_count=k,
        target_count=target_count,
        policy="distributed" if (step // max(k, 1)) % 2 == 0 else "clustered",
    )


def decode_case(
    model, field, decoder, adapter, record, config, device, dtype, step, k,
    training, sample_override=None,
):
    sample = (
        load_case_sample(adapter, record, config, step, k)
        if sample_override is None else sample_override
    )
    target_count = int(sample["target_gt"].shape[0])
    joint_training = training and bool(config.get("joint_image_training", False))
    if joint_training:
        vggt_has_trainable_parameters = any(
            parameter.requires_grad for parameter in model.parameters()
        )
        prediction, tokens = forward_trainable_real_k(
            model, sample["input"], device, dtype,
            track_gradients=vggt_has_trainable_parameters,
        )
        completion, _, _, frame, _ = decode_field(
            field, prediction, tokens, sample, config,
            posterior_tokens=None, sample_latent=False, force_prior=True,
        )
    else:
        prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
        with torch.no_grad():
            completion, _, _, frame, _ = decode_field(
                field, prediction, tokens, sample, config,
                posterior_tokens=None, sample_latent=False, force_prior=True,
            )

    selections = select_dense_indices(
        prediction, sample["valid"], visible_budget(config, k)
    )
    visible_anchor = clone_dictionary(
        gather_dense(prediction, selections),
        detach=not (
            joint_training
            and bool(config.get("train_visible_anchor_gradients", False))
        ),
    )
    if (
        joint_training
        and bool(config.get("train_visible_anchor_gradients", False))
        and bool(config.get("visible_anchor_appearance_only", True))
    ):
        for key in ("xyz", "rotation", "scale"):
            visible_anchor[key] = visible_anchor[key].detach()
    missing_anchor = clone_dictionary(
        completion,
        detach=not (
            joint_training
            and bool(config.get("train_missing_anchor_gradients", True))
        ),
    )
    missing_features = missing_anchor["_decoder_features"]
    source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    visible_features, visible_feature_index = gather_compact_visible_patch_features(
        tokens, selections, source_hw, patch_size=int(config.get("patch_size", 14))
    )
    visible_residual_gate, ownership_metrics = visible_surface_ownership_gate(
        prediction, sample, selections, config
    )
    if bool(config.get("force_exact_visible_output", False)):
        visible_residual_gate = torch.zeros_like(visible_residual_gate)
        ownership_metrics["visible_residual_gate_mean"] = 0.0
        ownership_metrics["visible_residual_gate_max"] = 0.0
        ownership_metrics["visible_exact_protection_fraction"] = 1.0
    unified, unified_missing, raw_decoder = decoder(
        visible_anchor, visible_features, missing_anchor, missing_features,
        frame.centre, frame.radius,
        visible_feature_index=visible_feature_index,
        visible_residual_gate=visible_residual_gate,
    )
    visibility_conflict_loss = unified_missing["opacity"].sum() * 0.0
    visibility_metrics = {
        "completion_visibility_gate_mean": 1.0,
        "completion_visibility_gate_min": 1.0,
        "completion_visibility_conflict_loss": 0.0,
        "completion_effective_count": float(unified_missing["xyz"].shape[0]),
        "completion_budget_limit": float(unified_missing["xyz"].shape[0]),
        "completion_budget_utilization": 1.0,
        "completion_front_conflict_fraction": 0.0,
    }
    if bool(config.get("completion_condition_visibility_gate", False)):
        unified_missing, _, visibility_conflict_loss, visibility_metrics = (
            completion_condition_visibility_gate(
                unified_missing, prediction, sample, frame, config, k
            )
        )
        # The visible prefix remains exactly as emitted by the unified decoder;
        # only the missing suffix receives the condition-visibility opacity.
        visible_count_for_gate = int(visible_anchor["xyz"].shape[0])
        unified = dict(unified)
        unified["opacity"] = torch.cat(
            (
                unified["opacity"][:visible_count_for_gate],
                unified_missing["opacity"],
            ),
            dim=0,
        )
    # Keep all three evaluation states explicit.  Earlier experiments called
    # visible+raw-proposal "anchor", which hid the true net completion gain.
    reconstruction_set = visible_anchor
    proposal_set = concatenate(visible_anchor, missing_anchor)
    detach_render_geometry = joint_training and bool(
        config.get("stable_render_detach_geometry", True)
    )
    unified_render_set = render_safe_gaussians(
        unified, detach_geometry=detach_render_geometry
    )

    render_long_side = int(
        config.get("validation_render_long_side", config["render_long_side"])
        if not training else config["render_long_side"]
    )
    render_hw = proportional_hw(source_hw, render_long_side)
    condition_extrinsics, condition_intrinsics, bottom = prepare_cameras(
        prediction, render_hw, source_hw=source_hw
    )
    condition_slots = (
        list(range(k))
        if (not training or bool(config.get("train_all_condition_views", False)))
        else [step % k]
    )
    with torch.no_grad():
        anchor_condition_loss, anchor_condition = render_metric_rows(
            reconstruction_set, condition_extrinsics, condition_intrinsics, bottom,
            sample["condition_gt"], sample["condition_mask"], sample["valid"],
            render_hw, condition_slots,
            full_loss_weight=float(config.get("condition_full_loss_weight", 1.0)),
            object_l1_weight=float(config.get("condition_object_l1_weight", 0.20)),
            object_dssim_weight=float(config.get("condition_object_dssim_weight", 0.0)),
        )
        _, proposal_condition = render_metric_rows(
            proposal_set, condition_extrinsics, condition_intrinsics, bottom,
            sample["condition_gt"], sample["condition_mask"], sample["valid"],
            render_hw, condition_slots,
            full_loss_weight=float(config.get("condition_full_loss_weight", 1.0)),
            object_l1_weight=float(config.get("condition_object_l1_weight", 0.20)),
            object_dssim_weight=float(config.get("condition_object_dssim_weight", 0.0)),
        )
    unified_condition_loss, unified_condition = render_metric_rows(
        unified_render_set, condition_extrinsics, condition_intrinsics, bottom,
        sample["condition_gt"], sample["condition_mask"], sample["valid"],
        render_hw, condition_slots,
        full_loss_weight=float(config.get("condition_full_loss_weight", 1.0)),
        object_l1_weight=float(config.get("condition_object_l1_weight", 0.20)),
        object_dssim_weight=float(config.get("condition_object_dssim_weight", 0.0)),
        reference_gaussians=reconstruction_set,
        reference_loss_weight=float(
            config.get("input_anchor_preservation_weight", 0.0)
        ),
    )

    # The dataset-to-VGGT Sim(3) is a gauge fit, not a learnable camera loss.
    # Back-propagating through its Umeyama SVD is undefined for repeated
    # singular values (common for clustered or nearly collinear cameras) and
    # intermittently poisons every upstream gradient.  Keep the alignment as
    # a detached calibration while target renders still supervise all Gaussian
    # attributes.  Condition-view cameras remain differentiable above.
    with torch.no_grad():
        target_extrinsics, target_intrinsics, alignment, similarity = align_dataset_cameras(
            prediction, sample, frame, device, return_similarity=True,
            mode=str(config.get("camera_alignment_mode", "hybrid_condition_sim3")),
        )
    target_intrinsics_render = scale_intrinsics(target_intrinsics, source_hw, render_hw)
    target_bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    target_slots = list(range(len(target_extrinsics)))
    with torch.no_grad():
        anchor_target_loss, anchor_target = render_metric_rows(
            reconstruction_set, target_extrinsics, target_intrinsics_render, target_bottom,
            sample["target_gt"], sample["target_mask"], sample["target_valid"],
            render_hw, target_slots,
            full_loss_weight=float(config.get("target_full_loss_weight", 1.0)),
            object_l1_weight=float(config.get("target_object_l1_weight", 0.20)),
            object_dssim_weight=float(config.get("target_object_dssim_weight", 0.0)),
        )
        _, proposal_target = render_metric_rows(
            proposal_set, target_extrinsics, target_intrinsics_render, target_bottom,
            sample["target_gt"], sample["target_mask"], sample["target_valid"],
            render_hw, target_slots,
            full_loss_weight=float(config.get("target_full_loss_weight", 1.0)),
            object_l1_weight=float(config.get("target_object_l1_weight", 0.20)),
            object_dssim_weight=float(config.get("target_object_dssim_weight", 0.0)),
        )
    unified_target_loss, unified_target = render_metric_rows(
        unified_render_set, target_extrinsics, target_intrinsics_render, target_bottom,
        sample["target_gt"], sample["target_mask"], sample["target_valid"],
        render_hw, target_slots,
        full_loss_weight=float(config.get("target_full_loss_weight", 1.0)),
        object_l1_weight=float(config.get("target_object_l1_weight", 0.20)),
        object_dssim_weight=float(config.get("target_object_dssim_weight", 0.0)),
    )

    camera_loss = unified_target_loss.new_zeros(())
    camera_metrics = {
        "camera_relative_rotation_rad": 0.0,
        "camera_relative_centre_loss": 0.0,
        "camera_intrinsic_loss": 0.0,
    }
    if bool(config.get("train_camera_head", False)) or not training:
        camera_loss, camera_metrics = camera_relative_supervision_loss(
            prediction, sample, source_hw, config
        )

    teacher_ray_loss = unified_target_loss.new_zeros(())
    teacher_ordered_loss = unified_target_loss.new_zeros(())
    teacher_metrics = {"teacher_ray_skipped": 1.0, "teacher_ordered_skipped": 1.0}
    if training and sample.get("teacher_gaussian_available", False):
        if float(config.get("teacher_ray_weight", 0.0)) > 0.0:
            teacher_ray_loss, ray_metrics = teacher_ray_distillation_loss(
                completion=unified_missing,
                teacher_splats=sample["teacher_object_gaussians"],
                condition_cameras=sample["condition_uco3d_cameras"],
                target_cameras=sample["target_uco3d_cameras"],
                target_masks=sample["target_mask"],
                target_valid=sample["target_valid"],
                target_extrinsics=target_extrinsics,
                target_intrinsics=target_intrinsics,
                similarity=similarity,
                alignment_metrics=alignment,
                render_size=proportional_hw(
                    source_hw, int(config["teacher_render_long_side"])
                ),
                maximum_teacher_points=int(config["teacher_maximum_points"]),
                device=device,
                maximum_centre_alignment_error=float(
                    config.get("teacher_maximum_centre_alignment_error", 0.5)
                ),
                maximum_rotation_alignment_degrees=float(
                    config.get("teacher_maximum_rotation_alignment_degrees", 25.0)
                ),
                alpha_weight=float(config.get("teacher_ray_alpha_weight", 0.25)),
                depth_weight=float(config.get("teacher_ray_depth_weight", 1.0)),
                source_hw=source_hw,
            )
            teacher_metrics.update(ray_metrics)
        slots = int(config.get("independent_directional_slots", 0))
        if slots > 0 and float(config.get("teacher_ordered_weight", 0.0)) > 0.0:
            teacher_ordered_loss, ordered_metrics = ordered_multisurface_loss(
                raw_completion=unified_missing,
                frame=frame,
                directions=field.object_directions,
                slots=slots,
                teacher_splats=sample["teacher_object_gaussians"],
                condition_cameras=sample["condition_uco3d_cameras"],
                target_cameras=sample["target_uco3d_cameras"],
                target_masks=sample["target_mask"],
                similarity=similarity,
                alignment_metrics=alignment,
                render_size=proportional_hw(
                    source_hw, int(config["teacher_render_long_side"])
                ),
                maximum_teacher_points=int(config["teacher_maximum_points"]),
                device=device,
                minimum_log_gap=float(
                    config.get("teacher_ordered_minimum_log_gap", 0.10)
                ),
                maximum_centre_alignment_error=float(
                    config.get("teacher_maximum_centre_alignment_error", 0.5)
                ),
                maximum_rotation_alignment_degrees=float(
                    config.get("teacher_maximum_rotation_alignment_degrees", 25.0)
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
            teacher_metrics.update(ordered_metrics)

    rank_loss = F.relu(
        unified_condition_loss - anchor_condition_loss.detach()
        + float(config.get("input_rank_margin", 0.002))
    )
    visible_count = int(visible_anchor["xyz"].shape[0])
    visible_identity_loss = identity_regularizer(raw_decoder[:visible_count])
    missing_identity_loss = identity_regularizer(raw_decoder[visible_count:])
    identity_loss = identity_regularizer(raw_decoder)
    structure_steps = int(config.get("structure_curriculum_steps", 0))
    structure_phase = bool(training and step < structure_steps)
    def phase_weight(name, default):
        if structure_phase:
            return float(config.get(f"structure_{name}", config.get(name, default)))
        return float(config.get(name, default))
    condition_loss_weight = phase_weight("condition_loss_weight", 1.0)
    target_loss_weight = phase_weight("target_loss_weight", 1.0)
    input_rank_weight = phase_weight("input_rank_weight", 0.75)
    teacher_ray_weight = phase_weight("teacher_ray_weight", 0.5)
    teacher_ordered_weight = phase_weight("teacher_ordered_weight", 0.1)
    camera_weight = phase_weight("camera_loss_weight", 0.0)
    loss = (
        condition_loss_weight * unified_condition_loss
        + target_loss_weight * unified_target_loss
        + input_rank_weight * rank_loss
        + float(config.get("identity_weight", 0.0)) * identity_loss
        + float(config.get("visible_identity_weight", 0.05)) * visible_identity_loss
        + float(config.get("missing_identity_weight", 0.002)) * missing_identity_loss
        + teacher_ray_weight * teacher_ray_loss
        + teacher_ordered_weight * teacher_ordered_loss
        + camera_weight * camera_loss
        + float(config.get("completion_visibility_conflict_weight", 0.0))
        * visibility_conflict_loss
    )
    unscaled_loss = loss
    loss_scale = float(config.get("loss_scale_by_k", {}).get(str(int(k)), 1.0))
    if training:
        loss = loss * loss_scale
    object_selector = unified_missing["branch_id"] == 0
    object_opacity = unified_missing["opacity"][object_selector]
    active_object_opacity = object_opacity[object_opacity > 0]
    row = {
        "scene": record["sequence_name"],
        "k": int(k),
        "target_view_count": target_count,
        "condition_policy": sample["policy"],
        "input_hw": list(source_hw),
        "loss": float(loss.detach()),
        "unscaled_loss": float(unscaled_loss.detach()),
        "loss_scale": loss_scale,
        "training_phase": "structure" if structure_phase else "joint_render",
        "condition_loss_weight_active": condition_loss_weight,
        "target_loss_weight_active": target_loss_weight,
        "teacher_ray_weight_active": teacher_ray_weight,
        "teacher_ordered_weight_active": teacher_ordered_weight,
        "camera_loss_weight_active": camera_weight,
        "condition_loss": float(unified_condition_loss.detach()),
        "target_loss": float(unified_target_loss.detach()),
        "rank_loss": float(rank_loss.detach()),
        "identity_loss": float(identity_loss.detach()),
        "visible_identity_loss": float(visible_identity_loss.detach()),
        "missing_identity_loss": float(missing_identity_loss.detach()),
        "completion_visibility_conflict_loss": float(
            visibility_conflict_loss.detach()
        ),
        "raw_decoder_abs_max": float(raw_decoder.detach().abs().max()),
        "decoded_opacity_max": float(unified["opacity"].detach().max()),
        "decoded_scale_max": float(unified["scale"].detach().max()),
        "condition_psnr_anchor": mean(anchor_condition, "psnr"),
        "condition_psnr_unified": mean(unified_condition, "psnr"),
        "condition_ssim_anchor": mean(anchor_condition, "ssim"),
        "condition_ssim_unified": mean(unified_condition, "ssim"),
        "condition_object_psnr_anchor": mean(anchor_condition, "object_psnr"),
        "condition_object_psnr_unified": mean(unified_condition, "object_psnr"),
        "condition_object_l1_anchor": mean(anchor_condition, "object_l1"),
        "condition_object_l1_unified": mean(unified_condition, "object_l1"),
        "condition_object_alpha_anchor": mean(anchor_condition, "object_alpha"),
        "condition_object_alpha_unified": mean(unified_condition, "object_alpha"),
        "condition_psnr_proposal": mean(proposal_condition, "psnr"),
        "condition_ssim_proposal": mean(proposal_condition, "ssim"),
        "condition_object_psnr_proposal": mean(proposal_condition, "object_psnr"),
        "condition_object_l1_proposal": mean(proposal_condition, "object_l1"),
        "condition_object_alpha_proposal": mean(proposal_condition, "object_alpha"),
        "condition_anchor_preservation_l1": mean(
            unified_condition, "anchor_preservation_l1"
        ),
        "target_psnr_anchor": mean(anchor_target, "psnr"),
        "target_psnr_unified": mean(unified_target, "psnr"),
        "target_ssim_anchor": mean(anchor_target, "ssim"),
        "target_ssim_unified": mean(unified_target, "ssim"),
        "target_object_psnr_anchor": mean(anchor_target, "object_psnr"),
        "target_object_psnr_unified": mean(unified_target, "object_psnr"),
        "target_object_l1_anchor": mean(anchor_target, "object_l1"),
        "target_object_l1_unified": mean(unified_target, "object_l1"),
        "target_object_alpha_anchor": mean(anchor_target, "object_alpha"),
        "target_object_alpha_unified": mean(unified_target, "object_alpha"),
        "target_psnr_proposal": mean(proposal_target, "psnr"),
        "target_ssim_proposal": mean(proposal_target, "ssim"),
        "target_object_psnr_proposal": mean(proposal_target, "object_psnr"),
        "target_object_l1_proposal": mean(proposal_target, "object_l1"),
        "target_object_alpha_proposal": mean(proposal_target, "object_alpha"),
        "teacher_ray_loss": float(teacher_ray_loss.detach()),
        "teacher_ordered_loss": float(teacher_ordered_loss.detach()),
        "camera_loss": float(camera_loss.detach()),
        "identity_loss": float(identity_loss.detach()),
        "visible_identity_loss": float(visible_identity_loss.detach()),
        "missing_identity_loss": float(missing_identity_loss.detach()),
        "visible_gaussian_count": int(visible_anchor["xyz"].shape[0]),
        "missing_gaussian_count": int(missing_anchor["xyz"].shape[0]),
        "missing_object_active_fraction": float(
            (object_opacity > 0).float().mean().detach()
        ) if object_opacity.numel() else 0.0,
        "missing_object_active_opacity": float(
            active_object_opacity.mean().detach()
        ) if active_object_opacity.numel() else 0.0,
        "independent_selected_count": float(
            missing_anchor.get("independent_selected_count", object_opacity.new_zeros(()))
        ),
        "density_selected_count": float(
            missing_anchor.get("density_selected_count", object_opacity.new_zeros(()))
        ),
        "teacher_available": float(sample.get("teacher_gaussian_available", False)),
        **visibility_metrics,
        **ownership_metrics,
        **camera_metrics,
        **{key: float(value) for key, value in teacher_metrics.items() if isinstance(value, (int, float))},
    }
    return loss, row


def main():
    args = parse_args()
    if args.detect_anomaly:
        torch.autograd.set_detect_anomaly(True, check_nan=True)
    config = load_experiment_config(args.config)
    if args.maximum_steps is not None:
        config["steps"] = min(int(config["steps"]), int(args.maximum_steps))
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed test split guard is not active")
    train_records = choose_records(protocol["train_scenes"], int(config["train_scenes"]))
    validation_records = choose_records(
        protocol["validation_scenes"], int(config["validation_scenes"])
    )
    if args.smoke_only:
        train_records = train_records[:2]
        validation_records = validation_records[:1]
        config["steps"] = 2
        config["validation_condition_counts"] = [1, 2]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.initial_field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, warm_start = load_model_and_field(model_args, config, device)
    joint_training = bool(config.get("joint_image_training", False))
    if joint_training:
        vggt_training = configure_trainable_vggt(model, config)
        field_training = configure_trainable_completion_field(field, config)
    else:
        vggt_training = {
            "trainable_vggt_parameters": 0,
            "train_vggt_top_blocks": 0,
        }
        field.requires_grad_(False).eval()
        field_training = {
            "trainable_field_parameters": 0,
            "trainable_field_prefixes": [],
        }
    decoder = UnifiedGaussianAttributeDecoder(
        visible_token_dim=2048,
        missing_feature_dim=int(config["query_dim"]),
        hidden_dim=int(config.get("unified_hidden_dim", 192)),
        latent_count=int(config.get("unified_latent_count", 0)),
        latent_depth=int(config.get("unified_latent_depth", 2)),
        latent_heads=int(config.get("unified_latent_heads", 8)),
        latent_memory_limit=int(config.get("unified_latent_memory_limit", 4096)),
        object_final_scale_cap_ratio=float(
            config.get("object_final_scale_cap_ratio", 0.0)
        ),
        background_final_scale_cap_ratio=float(
            config.get("background_final_scale_cap_ratio", 0.0)
        ),
    ).to(device)
    parameter_groups = [{
        "params": list(decoder.parameters()),
        "lr": float(config["learning_rate"]),
        "initial_lr": float(config["learning_rate"]),
        "name": "unified_decoder",
    }]
    if joint_training and bool(config.get("train_completion_field", True)):
        parameter_groups.append({
            "params": [p for p in field.parameters() if p.requires_grad],
            "lr": float(config.get("completion_learning_rate", config["learning_rate"])),
            "initial_lr": float(config.get("completion_learning_rate", config["learning_rate"])),
            "name": "completion_field",
        })
    if joint_training:
        camera_parameters = [
            parameter for parameter in model.camera_head.parameters()
            if parameter.requires_grad
        ]
        camera_parameter_ids = {id(parameter) for parameter in camera_parameters}
        trainable_vggt = [
            parameter for parameter in model.parameters()
            if parameter.requires_grad and id(parameter) not in camera_parameter_ids
        ]
        if trainable_vggt:
            parameter_groups.append({
                "params": trainable_vggt,
                "lr": float(config.get("vggt_learning_rate", 1e-6)),
                "initial_lr": float(config.get("vggt_learning_rate", 1e-6)),
                "name": "vggt_reconstruction",
            })
        if camera_parameters:
            parameter_groups.append({
                "params": camera_parameters,
                "lr": float(config.get("camera_learning_rate", 2e-7)),
                "initial_lr": float(config.get("camera_learning_rate", 2e-7)),
                "name": "vggt_camera",
            })
    optimizer = torch.optim.AdamW(
        parameter_groups,
        weight_decay=0.01,
        amsgrad=bool(config.get("optimizer_amsgrad", True)),
    )
    if args.resume is not None and args.initial_decoder is not None:
        raise ValueError("--resume and --initial-decoder are mutually exclusive")
    start_step, trace = 0, []
    if args.initial_decoder is not None:
        state = torch.load(args.initial_decoder, map_location="cpu")
        decoder.load_state_dict(state["unified_decoder"])
        if bool(config.get("load_field_from_initial_decoder", False)):
            if state.get("field") is None:
                raise ValueError("initial decoder checkpoint does not contain field state")
            field.load_state_dict(state["field"])
    if args.resume is not None:
        state = torch.load(args.resume, map_location="cpu")
        decoder.load_state_dict(state["unified_decoder"])
        if joint_training and "field" in state:
            field.load_state_dict(state["field"])
        if joint_training and "vggt_trainable" in state:
            named = dict(model.named_parameters())
            for name, value in state["vggt_trainable"].items():
                if name in named:
                    named[name].data.copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        start_step = int(state["step"])
        trace = list(state.get("trace", []))
    learning_rate_by_group = {
        "unified_decoder": float(config["learning_rate"]),
        "completion_field": float(
            config.get("completion_learning_rate", config["learning_rate"])
        ),
        "vggt_reconstruction": float(config.get("vggt_learning_rate", 1e-6)),
        "vggt_camera": float(config.get("camera_learning_rate", 2e-7)),
    }
    for group in optimizer.param_groups:
        group["initial_lr"] = learning_rate_by_group[group["name"]]

    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        train_records + validation_records,
        image_size=int(config["long_side"]),
        load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop",
        long_side=int(config["long_side"]),
        patch_size=int(config.get("patch_size", 14)),
        minimum_short_side=int(config.get("minimum_short_side", 168)),
    )
    counts = [int(value) for value in config["condition_counts"]]
    probabilities = config.get("condition_probabilities")
    if probabilities is None:
        probabilities = [1.0 / len(counts)] * len(counts)
    probabilities = [float(value) for value in probabilities]
    if len(probabilities) != len(counts) or sum(probabilities) <= 0:
        raise ValueError("condition_probabilities must match condition_counts")
    steps = int(config["steps"])
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    consecutive_nonfinite = 0
    total_nonfinite = 0
    total_gradient_spike_skips = 0
    consecutive_gradient_spike_skips = 0
    epoch_orders = {}

    def selection_for_step(selected_step):
        epoch = selected_step // len(train_records)
        if epoch not in epoch_orders:
            epoch_orders[epoch] = np.random.default_rng(seed + epoch).permutation(
                len(train_records)
            )
        selected_record = train_records[
            int(epoch_orders[epoch][selected_step % len(train_records)])
        ]
        step_rng = random.Random(
            f"joint-v12:{seed}:{selected_step}:{selected_record['sequence_name']}"
        )
        selected_k = (
            int(args.force_k)
            if args.force_k is not None
            else step_rng.choices(counts, weights=probabilities, k=1)[0]
        )
        if selected_k not in counts:
            raise ValueError(
                f"forced K={selected_k} is not in condition_counts={counts}"
            )
        return selected_record, selected_k

    use_prefetch = bool(config.get("prefetch_samples", True))
    executor = ThreadPoolExecutor(max_workers=1) if use_prefetch else None
    selection_step_offset = int(args.selection_step_offset)
    if use_prefetch:
        current_record, current_k = selection_for_step(
            start_step + selection_step_offset
        )
        current_future = executor.submit(
            load_case_sample, adapter, current_record, config,
            start_step + selection_step_offset, current_k,
        )
    for step in range(start_step, steps):
        warmup_steps = int(config.get("learning_rate_warmup_steps", 0))
        minimum_lr_scale = float(config.get("learning_rate_minimum_scale", 1.0))
        if warmup_steps > 0 and step < warmup_steps:
            lr_scale = float(step + 1) / float(warmup_steps)
        else:
            decay_steps = max(1, steps - warmup_steps)
            progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
            lr_scale = minimum_lr_scale + (1.0 - minimum_lr_scale) * (
                0.5 + 0.5 * math.cos(math.pi * progress)
            )
        for group in optimizer.param_groups:
            unfreeze_step = int(
                config.get(f"{group['name']}_unfreeze_step", 0)
            )
            group["lr"] = (
                float(group["initial_lr"]) * lr_scale
                if step >= unfreeze_step else 0.0
            )
        if use_prefetch:
            record, k = current_record, current_k
            sample = current_future.result()
            if step + 1 < steps:
                current_record, current_k = selection_for_step(
                    step + 1 + selection_step_offset
                )
                current_future = executor.submit(
                    load_case_sample, adapter, current_record, config,
                    step + 1 + selection_step_offset, current_k,
                )
        else:
            record, k = selection_for_step(step + selection_step_offset)
            sample = None
        decoder.train()
        if joint_training:
            model.train(any(parameter.requires_grad for parameter in model.parameters()))
            for head_name in (
                "camera_head", "depth_head", "point_head", "track_head",
                "dpt_feature_head", "gaussian_head",
            ):
                head = getattr(model, head_name, None)
                if head is not None and not any(
                    parameter.requires_grad for parameter in head.parameters()
                ):
                    head.eval()
            # Frozen memory/attention must remain deterministic even while the
            # selected missing-structure heads receive gradients.
            field.eval()
        optimizer.zero_grad(set_to_none=True)
        loss, row = decode_case(
            model, field, decoder, adapter, record, config, device, dtype,
            step=step, k=k, training=True, sample_override=sample,
        )
        if not torch.isfinite(loss):
            total_nonfinite += 1
            consecutive_nonfinite += 1
            component_names = (
                "loss", "condition_loss", "target_loss", "rank_loss",
                "identity_loss", "visible_identity_loss",
                "missing_identity_loss", "teacher_ray_loss",
                "teacher_ordered_loss", "raw_decoder_abs_max",
                "decoded_opacity_max", "decoded_scale_max",
            )
            components = " ".join(
                f"{name}={row.get(name, float('nan')):.6g}"
                for name in component_names
            )
            print(
                f"[train-skip {step + 1}/{steps}] scene={record['sequence_name']} "
                f"K={k} T={row.get('target_view_count')} "
                f"policy={row.get('condition_policy')} non-finite loss "
                f"total={total_nonfinite} consecutive={consecutive_nonfinite} "
                f"{components}",
                flush=True,
            )
            # The right-hand side of the next ``loss = decode_case(...)`` is
            # evaluated before Python releases the previous ``loss`` binding.
            # Without an explicit cleanup, skipped non-finite forwards retain
            # their full autograd graphs and eventually turn a numerical skip
            # into a CUDA OOM.
            optimizer.zero_grad(set_to_none=True)
            del loss, row, sample
            torch.cuda.empty_cache()
            if consecutive_nonfinite >= int(
                config.get("maximum_consecutive_nonfinite_skips", 5)
            ):
                raise FloatingPointError("repeated non-finite loss")
            continue
        if args.detect_anomaly:
            with torch.autograd.detect_anomaly(check_nan=True):
                loss.backward()
        else:
            loss.backward()
        trainable_parameters = [
            parameter for group in optimizer.param_groups
            for parameter in group["params"] if parameter.grad is not None
        ]
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters, float(config.get("gradient_clip", 1.0))
        )
        if not torch.isfinite(gradient_norm):
            bad_gradients = []
            for module_name, module in (
                ("decoder", decoder), ("field", field), ("vggt", model)
            ):
                for name, parameter in module.named_parameters():
                    if parameter.grad is None:
                        continue
                    finite = torch.isfinite(parameter.grad)
                    if not bool(finite.all()):
                        bad_gradients.append(
                            f"{module_name}.{name}:"
                            f"{float((~finite).float().mean()):.3e}"
                        )
            total_nonfinite += 1
            consecutive_nonfinite += 1
            print(
                f"[train-skip {step + 1}/{steps}] non-finite gradient "
                f"total={total_nonfinite} consecutive={consecutive_nonfinite} "
                f"parameters={bad_gradients[:24]}",
                flush=True,
            )
            optimizer.zero_grad(set_to_none=True)
            del loss, row, sample, gradient_norm
            torch.cuda.empty_cache()
            if consecutive_nonfinite >= int(
                config.get("maximum_consecutive_nonfinite_skips", 5)
            ):
                raise FloatingPointError("repeated non-finite gradients")
            continue
        maximum_update_gradient_norm = float(
            config.get("maximum_update_gradient_norm", float("inf"))
        )
        if float(gradient_norm) > maximum_update_gradient_norm:
            total_gradient_spike_skips += 1
            consecutive_gradient_spike_skips += 1
            optimizer.zero_grad(set_to_none=True)
            print(
                f"[train-spike-skip {step + 1}/{steps}] "
                f"scene={record['sequence_name']} K={k} "
                f"grad={float(gradient_norm):.4f} "
                f"threshold={maximum_update_gradient_norm:.4f} "
                f"total={total_gradient_spike_skips} "
                f"consecutive={consecutive_gradient_spike_skips}",
                flush=True,
            )
            del loss, row, sample, gradient_norm
            torch.cuda.empty_cache()
            if consecutive_gradient_spike_skips >= int(
                config.get("maximum_consecutive_gradient_spike_skips", 10)
            ):
                raise FloatingPointError("repeated extreme finite gradients")
            continue
        optimizer.step()
        consecutive_nonfinite = 0
        consecutive_gradient_spike_skips = 0
        row.update({
            "step": step + 1,
            "gradient_norm": float(gradient_norm),
            "learning_rate_scale": float(lr_scale),
            "elapsed_seconds": time.perf_counter() - started,
        })
        trace.append(row)
        print(
            f"[train {step + 1}/{steps}] scene={row['scene']} K={k} "
            f"T={row['target_view_count']} policy={row['condition_policy']} "
            f"hw={row['input_hw'][0]}x{row['input_hw'][1]} loss={row['loss']:.4f} "
            f"input={row['condition_psnr_anchor']:.3f}->{row['condition_psnr_unified']:.3f} "
            f"target={row['target_psnr_anchor']:.3f}->{row['target_psnr_unified']:.3f} "
            f"phase={row['training_phase']} "
            f"teacher_ray={row['teacher_ray_loss']:.4f} "
            f"teacher_ordered={row['teacher_ordered_loss']:.4f} "
            f"camera={row['camera_loss']:.4f} "
            f"miss_alpha={row['missing_object_active_opacity']:.3f} "
            f"vis_gate={row['completion_visibility_gate_mean']:.3f} "
            f"keep={row['completion_effective_count']:.0f}/"
            f"{row['completion_budget_limit']:.0f} "
            f"sel={row['independent_selected_count']:.0f}/"
            f"{row['density_selected_count']:.0f} grad={row['gradient_norm']:.4f}",
            flush=True,
        )
        if not args.no_checkpoint and (
            (step + 1) % int(config.get("checkpoint_every", 50)) == 0
            or step + 1 == steps
        ):
            torch.save({
                "step": step + 1,
                "unified_decoder": decoder.state_dict(),
                "field": field.state_dict() if joint_training else None,
                "vggt_trainable": {
                    name: parameter.detach().cpu()
                    for name, parameter in model.named_parameters()
                    if parameter.requires_grad
                } if joint_training else {},
                "optimizer": optimizer.state_dict(),
                "python_rng_state": random.getstate(),
                "numpy_rng_state": np.random.get_state(),
                "torch_rng_state": torch.get_rng_state(),
                "cuda_rng_state": torch.cuda.get_rng_state_all(),
                "trace": trace,
                "config": config,
                "warm_start": warm_start,
            }, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")

        # Do not keep the previous step's scalar/autograd references alive
        # while the following VGGT forward is being allocated.
        del loss, row, sample, gradient_norm

    if executor is not None:
        executor.shutdown(wait=True)

    if args.skip_validation:
        print(
            f"[diagnostic-complete] steps={steps} "
            f"nonfinite={total_nonfinite} spikes={total_gradient_spike_skips}",
            flush=True,
        )
        return

    decoder.eval(); field.eval(); model.eval()
    validation_rows = []
    validation_counts = [int(value) for value in config["validation_condition_counts"]]
    for scene_index, record in enumerate(validation_records):
        for k in validation_counts:
            with torch.no_grad():
                _, row = decode_case(
                    model, field, decoder, adapter, record, config, device, dtype,
                    step=300000 + scene_index, k=k, training=False,
                )
            validation_rows.append(row)
            print(
                f"[val {len(validation_rows)}/{len(validation_records) * len(validation_counts)}] "
                f"scene={row['scene']} K={k} hw={row['input_hw'][0]}x{row['input_hw'][1]} "
                f"input={row['condition_psnr_anchor']:.3f}->{row['condition_psnr_unified']:.3f} "
                f"target={row['target_psnr_anchor']:.3f}->{row['target_psnr_unified']:.3f}",
                flush=True,
            )
            torch.cuda.empty_cache()
    paired = {
        "protocol": config.get(
            "protocol_name",
            "uco3d_vggt_long_side518_surface_ownership_teacher_gaussian_v2",
        ),
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "rows": validation_rows,
        "aggregate": aggregate(validation_rows),
    }
    (args.output / "paired_validation.json").write_text(json.dumps(paired, indent=2) + "\n")
    summary = {
        "stage": config.get(
            "stage_name", "surface_ownership_missing_teacher_distillation_full7700_v2"
        ),
        "completed": True,
        "steps": steps,
        "train_scenes": len(train_records),
        "validation_scenes": len(validation_records),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "trainable_decoder_parameters": sum(p.numel() for p in decoder.parameters()),
        **field_training,
        **vggt_training,
        "total_nonfinite_skips": total_nonfinite,
        "total_gradient_spike_skips": total_gradient_spike_skips,
        "aggregate": paired["aggregate"],
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

