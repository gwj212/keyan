#!/usr/bin/env python3
"""Train the AdaPoinTr-candidate + VGGT-image-feature Gaussian bridge.

Only the fixed 300-scene training split and 30-scene internal validation split
are loaded.  AdaPoinTr and VGGT-G remain frozen.  The trainable bridge predicts
candidate ownership and local Gaussian attributes from projected VGGT tokens.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
import shutil
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT), str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from adapointr_vggt_gaussian_bridge import (
    AdaPoinTrVGGTGaussianBridge, select_groups, world_completion,
)
from completion_head import append_completion, predicted_foreground_probability
from evaluate_teacher_oracle_stage_a import transform_teacher
from gaussian_render_helpers import prepare_cameras, rasterize, rp, view_metrics
from surface_split_vggt_adapter import canonical_visible_features
from teacher_3d_complement import deterministic_spatial_sample, projected_visibility
from train_anisotropic_real_k import (
    align_dataset_cameras, dataset_cameras, forward_real_k, scale_intrinsics,
)
from train_geodiff_vggt_stage1 import scene_gaussians
from train_teacher_local_surface_autoencoder import local_reconstruction_loss
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from vggt.models.vggt import VGGT


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--adapointr-checkpoint", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--oracle-warm-start", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def load_vggt(stage2a: Path, device: torch.device):
    checkpoint = torch.load(stage2a, map_location="cpu", weights_only=False)
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    rp.load_reconstruction_checkpoint(model, Path("/root/vggt/ckpts/ckpt.pth"))
    model.load_state_dict(checkpoint["vggt_state"], strict=False)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True
    return model


def load_adapointr(root: Path, checkpoint_path: Path, device: torch.device):
    # VGGT and the official PoinTr repository both expose a top-level
    # ``utils`` package.  Remove only the already-imported top-level aliases
    # before importing PoinTr; fully-qualified ``vggt.*`` modules stay alive.
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils.") or name == "models":
            del sys.modules[name]
    sys.path.insert(0, str(root))
    pointr_utils = types.ModuleType("utils")
    pointr_utils.__path__ = [str(root / "utils")]
    pointr_utils.__package__ = "utils"
    sys.modules["utils"] = pointr_utils
    previous = Path.cwd()
    os.chdir(root)
    from utils.config import cfg_from_yaml_file
    from models import build_model_from_cfg
    config = cfg_from_yaml_file(str(root / "cfgs/ShapeNet55_models/AdaPoinTr.yaml"))
    model = build_model_from_cfg(config.model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    raw = checkpoint.get("model", checkpoint.get("base_model"))
    state = {name.replace("module.", ""): value for name, value in raw.items()}
    model.load_state_dict(state, strict=True)
    model.to(device).eval().requires_grad_(False)
    os.chdir(previous)
    return model


def broad_sample(points: torch.Tensor, count: int) -> torch.Tensor:
    indices = torch.arange(len(points), device=points.device)
    indices = deterministic_spatial_sample(points, indices, count)
    if len(indices) < count:
        repeats = (count + len(indices) - 1) // max(len(indices), 1)
        indices = indices.repeat(repeats)[:count]
    return points[indices]


@torch.no_grad()
def adapointr_candidates(prior, visible_world, similarity, frame, count):
    scale = similarity["scale"].to(visible_world).abs().clamp_min(1e-8)
    rotation = similarity["rotation"].to(visible_world)
    translation = similarity["translation"].to(visible_world)
    # Inverse of VGGT = s * dataset @ R.T + t.  AdaPoinTr was adapted in the
    # aligned uCO3D/Teacher coordinate gauge, so proposal orientation is not
    # allowed to drift with the arbitrary VGGT reconstruction gauge.
    visible_data = ((visible_world - translation) @ rotation) / scale
    partial = broad_sample(visible_data, 2048)
    centre = partial.mean(dim=0)
    radius = torch.linalg.vector_norm(partial - centre, dim=-1).amax().clamp_min(1e-5)
    normalized = (partial - centre) / radius
    prediction_data = prior(normalized[None])[-1][0].float() * radius + centre
    prediction_world = scale * (prediction_data @ rotation.T) + translation
    candidate_normalized = (prediction_world - frame.centre) / frame.radius
    visible_normalized = (visible_world - frame.centre) / frame.radius
    distance = torch.cdist(candidate_normalized, visible_normalized).amin(dim=1)
    eligible = torch.nonzero(distance > 0.015, as_tuple=False)[:, 0]
    if len(eligible) < 32:
        eligible = torch.topk(distance, min(count, len(distance))).indices
    chosen = deterministic_spatial_sample(candidate_normalized, eligible, count)
    if len(chosen) < count:
        chosen = chosen.repeat((count + len(chosen) - 1) // len(chosen))[:count]
    return candidate_normalized[chosen], distance[chosen]


@torch.no_grad()
def imageonly_adapointr_candidates(prior, prediction, visible_world, source_hw, count):
    """Propose points in a first-predicted-camera gauge without GT cameras."""
    extrinsics, _, _ = prepare_cameras(prediction, source_hw, source_hw=source_hw)
    rotation = extrinsics[0, :3, :3].float()
    translation = extrinsics[0, :3, 3].float()
    visible_camera = visible_world.float() @ rotation.T + translation
    partial = broad_sample(visible_camera, 2048)
    centre = partial.mean(dim=0)
    radius = torch.linalg.vector_norm(partial - centre, dim=-1).amax().clamp_min(1e-5)
    visible_normalized = (visible_camera - centre) / radius
    proposal = prior(((partial - centre) / radius)[None])[-1][0].float()
    distance = torch.cdist(proposal, visible_normalized).amin(dim=1)
    eligible = torch.nonzero(distance > 0.015, as_tuple=False)[:, 0]
    if len(eligible) < 32:
        eligible = torch.topk(distance, min(count, len(distance))).indices
    chosen = deterministic_spatial_sample(proposal, eligible, count)
    if len(chosen) < count:
        chosen = chosen.repeat((count + len(chosen) - 1) // len(chosen))[:count]
    candidate_normalized = proposal[chosen]
    candidate_camera = candidate_normalized * radius + centre
    candidate_world = (candidate_camera - translation) @ rotation
    canonical = {
        "rotation": rotation, "translation": translation,
        "centre": centre, "radius": radius,
        "visible_normalized": visible_normalized,
    }
    return candidate_normalized, candidate_world, distance[chosen], canonical


@torch.no_grad()
def project_patch_features(prediction, tokens, candidate_world, source_hw, patch_size=14):
    height, width = int(source_hw[0]), int(source_hw[1])
    patch_height, patch_width = height // patch_size, width // patch_size
    if patch_height * patch_width != tokens.shape[2]:
        raise ValueError(
            f"patch grid {patch_height}x{patch_width} != tokens {tokens.shape[2]}"
        )
    extrinsics, intrinsics, _ = prepare_cameras(
        prediction, source_hw, source_hw=source_hw
    )
    rotation, translation = extrinsics[:, :3, :3], extrinsics[:, :3, 3]
    camera = torch.einsum("kij,nj->kni", rotation, candidate_world) + translation[:, None]
    z = camera[..., 2]
    safe = z.clamp_min(1e-5)
    u = intrinsics[:, None, 0, 0] * camera[..., 0] / safe + intrinsics[:, None, 0, 2]
    v = intrinsics[:, None, 1, 1] * camera[..., 1] / safe + intrinsics[:, None, 1, 2]
    valid = (z > 1e-4) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    x = torch.floor(u / patch_size).long().clamp(0, patch_width - 1)
    y = torch.floor(v / patch_size).long().clamp(0, patch_height - 1)
    linear = y * patch_width + x
    per_view = torch.stack([tokens[0, k, linear[k]] for k in range(tokens.shape[1])])
    weight = valid[..., None].float()
    global_feature = tokens[0].mean(dim=(0, 1))
    projected = (per_view * weight).sum(dim=0) / weight.sum(dim=0).clamp_min(1.0)
    no_projection = weight.sum(dim=0)[:, 0] == 0
    projected[no_projection] = global_feature
    return projected, global_feature, valid.float().mean(dim=0)


def active_teacher_indices(teacher, device):
    opacity = torch.sigmoid(teacher.opacities.flatten()).to(device)
    active = torch.isfinite(teacher.means.to(device)).all(dim=1) & (opacity > 0.02)
    if getattr(teacher, "fg_mask", None) is not None:
        active &= teacher.fg_mask.to(device).bool()
    return active


@torch.no_grad()
def make_case(prior, vggt, adapter, record, step, k, policy, config, device, dtype):
    sample = adapter.load_sample(
        record, step=step, condition_count=k,
        target_count=int(config["target_views"]), policy=policy,
    )
    if not sample.get("teacher_gaussian_available", False):
        return None
    prediction, tokens = forward_real_k(vggt, sample["input"], device, dtype)
    foreground = predicted_foreground_probability(prediction, sample["valid"], k)
    base = scene_gaussians(prediction, sample["valid"])
    visible_features, frame, frame_metrics = canonical_visible_features(
        base, foreground, sample["valid"], k, int(config["visible_points"])
    )
    visible_world = visible_features[0, :, :3] * frame.radius + frame.centre
    target_extrinsics, target_intrinsics, alignment, similarity = align_dataset_cameras(
        prediction, sample, frame, device, return_similarity=True,
        mode=str(config["camera_alignment_mode"]),
    )
    imageonly = bool(config.get("imageonly_camera_canonical", False))
    source_hw = tuple(sample["input"].shape[-2:])
    if imageonly:
        candidate_norm, candidate_world, visible_distance, canonical = (
            imageonly_adapointr_candidates(
                prior, prediction, visible_world, source_hw,
                int(config["candidate_count"]),
            )
        )
    else:
        candidate_norm, visible_distance = adapointr_candidates(
            prior, visible_world, similarity, frame, int(config["candidate_count"])
        )
        candidate_world = candidate_norm * frame.radius + frame.centre
        canonical = None
    image_feature, global_feature, projection_fraction = project_patch_features(
        prediction, tokens[:, :k], candidate_world, source_hw
    )

    teacher = sample["teacher_object_gaussians"]
    condition_visibility, _ = projected_visibility(
        teacher, sample["condition_uco3d_cameras"],
        int(config["teacher_visibility_size"]), device,
    )
    active = active_teacher_indices(teacher, device)
    hidden = active & ~condition_visibility.any(dim=0)
    hidden_indices = torch.nonzero(hidden, as_tuple=False)[:, 0]
    hidden_indices = deterministic_spatial_sample(
        teacher.means.to(device), hidden_indices, int(config["maximum_hidden_teacher"])
    )
    if len(hidden_indices) < int(config["slots_per_candidate"]):
        return None
    if imageonly:
        visible_teacher_indices = torch.nonzero(
            active & condition_visibility.any(dim=0), as_tuple=False
        )[:, 0]
        if len(visible_teacher_indices) < 32:
            return None
        visible_teacher_indices = deterministic_spatial_sample(
            teacher.means.to(device), visible_teacher_indices, 2048
        )
        first_dataset_camera, _ = dataset_cameras(
            sample["condition_views"][:1], source_hw
        )
        teacher_rotation = first_dataset_camera[0, :3, :3].to(device).float()
        visible_teacher_cpu = visible_teacher_indices.to(teacher.means.device)
        teacher_visible_camera = (
            teacher.means[visible_teacher_cpu].to(device).float()
            @ teacher_rotation.T
        )
        teacher_centre = teacher_visible_camera.mean(dim=0)
        teacher_radius = torch.linalg.vector_norm(
            teacher_visible_camera - teacher_centre, dim=-1
        ).amax().clamp_min(1e-5)
        teacher_similarity = {
            "scale": teacher_radius.reciprocal(),
            "rotation": teacher_rotation,
            "translation": -teacher_centre / teacher_radius,
        }
        hidden_world = transform_teacher(
            teacher, hidden_indices, teacher_similarity, device
        )
        hidden_norm = hidden_world["xyz"]
    else:
        hidden_world = transform_teacher(teacher, hidden_indices, similarity, device)
        hidden_norm = (hidden_world["xyz"] - frame.centre) / frame.radius
    distance = torch.cdist(candidate_norm, hidden_norm)
    nearest_distance, nearest_index = torch.topk(
        distance, int(config["slots_per_candidate"]), dim=1, largest=False
    )
    ownership = nearest_distance[:, 0] <= float(config["ownership_radius"])
    slot_ownership = nearest_distance <= float(
        config.get("slot_ownership_radius", config["ownership_radius"])
    )
    selected = nearest_index
    # Invalid trailing slots receive a duplicate of the nearest valid surface
    # for the correspondence loss. Their independent occupancy target remains
    # zero, so they cannot create eight erroneous splats as a group.
    selected = torch.where(slot_ownership, selected, selected[:, :1].expand_as(selected))
    target_log_scale = torch.log(hidden_world["scale"][selected].clamp_min(1e-8))
    if not imageonly:
        target_log_scale = target_log_scale - frame.radius.log()
    target_grouped = torch.cat((
        hidden_norm[selected],
        target_log_scale,
        hidden_world["opacity"][selected], hidden_world["color"][selected],
        hidden_world["rotation"][selected],
    ), dim=-1)
    radial = torch.linalg.vector_norm(candidate_norm, dim=-1, keepdim=True)
    if imageonly:
        visible_norm = canonical["visible_normalized"]
        normal = F.normalize(
            visible_features[0, :, 10:13] @ canonical["rotation"].T,
            dim=-1, eps=1e-8,
        )
        visible_log_scale = (
            visible_features[0, :, 3:6]
            + torch.log(frame.radius / canonical["radius"])
        ).clamp(-9.0, 1.0)
        canonical_visible = torch.cat((
            visible_norm, visible_log_scale, visible_features[0, :, 6:10], normal,
        ), dim=-1)
    else:
        visible_norm = visible_features[0, :, :3]
        canonical_visible = visible_features[0]
    candidate_to_visible = torch.cdist(candidate_norm, visible_norm)
    nearest_visible_index = candidate_to_visible.argmin(dim=1)
    nearest_visible_feature = canonical_visible[nearest_visible_index]
    scale_anchor = nearest_visible_feature[:, 3:6]
    geometry = torch.cat((
        candidate_norm, visible_distance[:, None], radial,
        projection_fraction[:, None],
        torch.full_like(radial, k / 8.0),
        nearest_visible_feature,
    ), dim=-1)
    case = {
        "scene": record["sequence_name"], "K": k, "policy": policy,
        "candidate_xyz": candidate_norm.cpu(),
        "projected_patch": image_feature.half().cpu(),
        "global_patch": global_feature.half().cpu(),
        "geometry": geometry.cpu(), "ownership": ownership.float().cpu(),
        "slot_ownership": slot_ownership.float().cpu(),
        "scale_anchor": scale_anchor.cpu(),
        "target_grouped": target_grouped.cpu(),
        "hidden_xyz": hidden_norm.cpu(),
        "frame_metrics": {
            **frame_metrics, **alignment,
            "imageonly_camera_canonical": imageonly,
            "canonical_radius": float(canonical["radius"]) if imageonly else None,
        },
    }
    runtime = {
        "sample": sample, "prediction": prediction, "base": base,
        "frame": frame, "target_extrinsics": target_extrinsics,
        "target_intrinsics": target_intrinsics,
    }
    return case, runtime


def move_case(case, device):
    return {
        "candidate_xyz": case["candidate_xyz"].to(device, non_blocking=True)[None],
        "projected_patch": case["projected_patch"].to(device, non_blocking=True).float()[None],
        "global_patch": case["global_patch"].to(device, non_blocking=True).float()[None],
        "geometry": case["geometry"].to(device, non_blocking=True)[None],
        "ownership": case["ownership"].to(device, non_blocking=True)[None],
        "slot_ownership": case["slot_ownership"].to(device, non_blocking=True)[None],
        "scale_anchor": case["scale_anchor"].to(device, non_blocking=True)[None],
        "target_grouped": case["target_grouped"].to(device, non_blocking=True)[None],
    }


def bridge_loss(model, case, config, device):
    row = move_case(case, device)
    prediction = model(
        row["candidate_xyz"], row["projected_patch"],
        row["global_patch"], row["geometry"], row["scale_anchor"],
    )
    labels = row["ownership"]
    positives = labels > 0.5
    positive_count = positives.sum().clamp_min(1)
    negative_count = (~positives).sum().clamp_min(1)
    pos_weight = (negative_count.float() / positive_count.float()).clamp(1.0, 8.0)
    group_bce = F.binary_cross_entropy_with_logits(
        prediction["ownership_logits"], labels, pos_weight=pos_weight,
        reduction="none",
    )
    group_probability = torch.sigmoid(prediction["ownership_logits"])
    group_pt = torch.where(labels > 0.5, group_probability, 1.0 - group_probability)
    ownership_loss = (
        (1.0 - group_pt).pow(float(config.get("focal_gamma", 0.0))) * group_bce
    ).mean()
    slot_labels = row["slot_ownership"]
    slot_positive = slot_labels.sum().clamp_min(1)
    slot_negative = (slot_labels.numel() - slot_labels.sum()).clamp_min(1)
    slot_pos_weight = (slot_negative / slot_positive).clamp(1.0, 8.0)
    slot_bce = F.binary_cross_entropy_with_logits(
        prediction["slot_occupancy_logits"], slot_labels,
        pos_weight=slot_pos_weight, reduction="none",
    )
    slot_probability = torch.sigmoid(prediction["slot_occupancy_logits"])
    slot_pt = torch.where(slot_labels > 0.5, slot_probability, 1.0 - slot_probability)
    slot_loss = (
        (1.0 - slot_pt).pow(float(config.get("focal_gamma", 0.0))) * slot_bce
    ).mean()
    if bool(positives[0].any()):
        selected_prediction = select_groups(prediction, positives[0])
        selected_target = row["target_grouped"][:, positives[0]]
        local_loss, metrics = local_reconstruction_loss(
            selected_prediction, selected_target, config
        )
    else:
        local_loss = prediction["xyz"].sum() * 0.0
        metrics = {"local_ot": 0.0, "precision_p95": 0.0, "coverage_p95": 0.0,
                   "scale_l1": 0.0, "opacity_l1": 0.0, "color_l1": 0.0,
                   "quaternion_loss": 0.0}
    probability = group_probability
    truth = labels > 0.5
    accepted = probability >= 0.5
    tp = (accepted & truth).sum().float()
    metrics.update({
        "ownership_bce": float(ownership_loss.detach()),
        "slot_occupancy_bce": float(slot_loss.detach()),
        "ownership_precision": float(tp / accepted.sum().clamp_min(1)),
        "ownership_recall": float(tp / truth.sum().clamp_min(1)),
        "positive_fraction": float(truth.float().mean()),
        "accepted_fraction": float(accepted.float().mean()),
        "slot_precision": float(
            ((slot_probability >= 0.5) & (slot_labels > 0.5)).sum()
            / (slot_probability >= 0.5).sum().clamp_min(1)
        ),
        "slot_recall": float(
            ((slot_probability >= 0.5) & (slot_labels > 0.5)).sum()
            / (slot_labels > 0.5).sum().clamp_min(1)
        ),
    })
    loss = (
        float(config["ownership_weight"]) * ownership_loss
        + float(config.get("slot_occupancy_weight", 0.0)) * slot_loss
        + float(config["local_weight"]) * local_loss
    )
    return loss, metrics, prediction


@torch.no_grad()
def local_validate(model, cases, config, device):
    model.eval(); rows = []
    for case in cases:
        _, metrics, prediction = bridge_loss(model, case, config, device)
        hidden = case["hidden_xyz"].to(device)
        group_active = torch.sigmoid(prediction["ownership_logits"][0]) >= 0.5
        slot_active = torch.sigmoid(prediction["slot_occupancy_logits"][0]) >= 0.5
        active = group_active[:, None] & slot_active
        predicted = prediction["xyz_grouped"][0][active]
        if len(predicted):
            coverage = torch.cdist(hidden, predicted).amin(dim=1).mean()
        else:
            coverage = hidden.new_tensor(2.0)
        rows.append({"scene": case["scene"], "K": case["K"],
                     "hidden_coverage_mean": float(coverage), **metrics})
    by_k = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in rows if row["K"] == k]
        by_k[str(k)] = {
            key: float(np.mean([row[key] for row in subset]))
            for key in subset[0] if key not in ("scene", "K")
        }
    return by_k, rows


def proportional_hw(source_hw, long_side):
    height, width = int(source_hw[0]), int(source_hw[1])
    scale = float(long_side) / max(height, width)
    return max(32, round(height * scale)), max(32, round(width * scale))


def render_finetune_loss(prediction, runtime, config, step):
    """Real target-view render supervision plus input-view preservation."""

    completion = world_completion(
        prediction, runtime["frame"].centre, runtime["frame"].radius
    )
    base, sample = runtime["base"], runtime["sample"]
    candidate = append_completion(base, completion)
    source_hw = tuple(sample["input"].shape[-2:])
    render_hw = proportional_hw(source_hw, int(config["render_train_long_side"]))
    bottom = runtime["target_extrinsics"].new_tensor([[0., 0., 0., 1.]])

    target_slot = int(step % len(runtime["target_extrinsics"]))
    target_intrinsics = scale_intrinsics(
        runtime["target_intrinsics"], render_hw, source_hw=source_hw
    )
    target = F.interpolate(
        sample["target_gt"][target_slot:target_slot+1].to(base["xyz"].device),
        render_hw, mode="bilinear", align_corners=False, antialias=True,
    )[0]
    mask = F.interpolate(
        sample["target_mask"][target_slot:target_slot+1, None].to(base["xyz"].device),
        render_hw, mode="nearest",
    )[0, 0]
    valid = F.interpolate(
        sample["target_valid"][target_slot:target_slot+1, None].float().to(base["xyz"].device),
        render_hw, mode="nearest",
    )[0, 0]
    with torch.no_grad():
        _, base_alpha = rasterize(
            base, runtime["target_extrinsics"][target_slot],
            target_intrinsics[target_slot], bottom, render_hw,
        )
    rgb, alpha = rasterize(
        candidate, runtime["target_extrinsics"][target_slot],
        target_intrinsics[target_slot], bottom, render_hw,
    )
    target_metric = view_metrics(rgb, alpha, target, mask, valid)
    missing_weight = mask * valid * (1.0 - base_alpha.detach())
    missing_alpha = ((1.0 - alpha) * missing_weight).sum() / missing_weight.sum().clamp_min(1.0)
    dilated = F.max_pool2d(mask[None, None], 9, stride=1, padding=4)[0, 0]
    _, completion_alpha = rasterize(
        completion, runtime["target_extrinsics"][target_slot],
        target_intrinsics[target_slot], bottom, render_hw,
    )
    outside = valid * (1.0 - dilated)
    leakage = (completion_alpha * outside).sum() / outside.sum().clamp_min(1.0)

    condition_extrinsics, condition_intrinsics, condition_bottom = prepare_cameras(
        runtime["prediction"], render_hw, source_hw=source_hw
    )
    condition_slot = int(step % len(condition_extrinsics))
    with torch.no_grad():
        base_rgb, base_condition_alpha = rasterize(
            base, condition_extrinsics[condition_slot],
            condition_intrinsics[condition_slot], condition_bottom, render_hw,
        )
    condition_rgb, condition_alpha = rasterize(
        candidate, condition_extrinsics[condition_slot],
        condition_intrinsics[condition_slot], condition_bottom, render_hw,
    )
    condition_valid = F.interpolate(
        sample["valid"][condition_slot:condition_slot+1, None].float().to(base["xyz"].device),
        render_hw, mode="nearest",
    )[0, 0]
    pixels = condition_valid.sum().clamp_min(1.0)
    preservation = (
        ((condition_rgb - base_rgb).abs().mean(0) * condition_valid).sum() / pixels
        + 0.25 * ((condition_alpha - base_condition_alpha).abs() * condition_valid).sum() / pixels
    )
    loss = (
        float(config["render_object_l1_weight"]) * target_metric["object_loss"]
        + float(config["render_object_dssim_weight"]) * target_metric["object_dssim_loss"]
        + float(config["render_missing_alpha_weight"]) * missing_alpha
        + float(config["render_leakage_weight"]) * leakage
        + float(config["input_preservation_weight"]) * preservation
    )
    metrics = {
        "render_object_l1": float(target_metric["object_loss"].detach()),
        "render_object_dssim": float(target_metric["object_dssim_loss"].detach()),
        "render_missing_alpha": float(missing_alpha.detach()),
        "render_leakage": float(leakage.detach()),
        "input_preservation": float(preservation.detach()),
    }
    return loss, metrics


@torch.no_grad()
def render_validation(model, prior, vggt, adapter, records, config, device, dtype):
    model.eval(); detailed = []; condition_detailed = []
    for scene_index, record in enumerate(records):
        for k in (1, 2, 4, 8):
            step = int(config["validation_step_base"]) + scene_index * 4 + k
            policy = "distributed" if (scene_index + k) % 2 == 0 else "clustered"
            prepared = make_case(
                prior, vggt, adapter, record, step, k, policy,
                config, device, dtype,
            )
            if prepared is None:
                continue
            case, runtime = prepared
            _, local_metrics, prediction = bridge_loss(model, case, config, device)
            completion = world_completion(
                prediction, runtime["frame"].centre, runtime["frame"].radius
            )
            base, sample = runtime["base"], runtime["sample"]
            candidate = append_completion(base, completion)
            render_hw = proportional_hw(
                sample["input"].shape[-2:], int(config["validation_render_long_side"])
            )
            target_intrinsics = scale_intrinsics(
                runtime["target_intrinsics"], render_hw,
                source_hw=tuple(sample["input"].shape[-2:]),
            )
            bottom = runtime["target_extrinsics"].new_tensor([[0., 0., 0., 1.]])
            for slot in range(len(runtime["target_extrinsics"])):
                target = F.interpolate(
                    sample["target_gt"][slot:slot+1].to(device), render_hw,
                    mode="bilinear", align_corners=False, antialias=True,
                )[0]
                mask = F.interpolate(
                    sample["target_mask"][slot:slot+1, None].to(device), render_hw,
                    mode="nearest",
                )[0, 0]
                valid = F.interpolate(
                    sample["target_valid"][slot:slot+1, None].float().to(device),
                    render_hw, mode="nearest",
                )[0, 0]
                row = {"scene": case["scene"], "K": k, "view": slot,
                       **local_metrics}
                for name, gaussians in (("base", base), ("candidate", candidate)):
                    rgb, alpha = rasterize(
                        gaussians, runtime["target_extrinsics"][slot],
                        target_intrinsics[slot], bottom, render_hw,
                    )
                    metric = view_metrics(rgb, alpha, target, mask, valid)
                    for key, value in metric.items():
                        if key not in ("loss", "object_loss", "object_dssim_loss"):
                            row[f"{name}_{key}"] = float(value)
                detailed.append(row)
            condition_extrinsics, condition_intrinsics, condition_bottom = prepare_cameras(
                runtime["prediction"], render_hw,
                source_hw=tuple(sample["input"].shape[-2:]),
            )
            for slot in range(len(condition_extrinsics)):
                target = F.interpolate(
                    sample["condition_gt"][slot:slot+1].to(device), render_hw,
                    mode="bilinear", align_corners=False, antialias=True,
                )[0]
                mask = F.interpolate(
                    sample["condition_mask"][slot:slot+1, None].to(device),
                    render_hw, mode="nearest",
                )[0, 0]
                valid = F.interpolate(
                    sample["valid"][slot:slot+1, None].float().to(device),
                    render_hw, mode="nearest",
                )[0, 0]
                row = {"scene": case["scene"], "K": k, "view": slot}
                for name, gaussians in (("base", base), ("candidate", candidate)):
                    rgb, alpha = rasterize(
                        gaussians, condition_extrinsics[slot],
                        condition_intrinsics[slot], condition_bottom, render_hw,
                    )
                    metric = view_metrics(rgb, alpha, target, mask, valid)
                    for key, value in metric.items():
                        if key not in ("loss", "object_loss", "object_dssim_loss"):
                            row[f"{name}_{key}"] = float(value)
                condition_detailed.append(row)
            print(f"[render-val {scene_index+1}/{len(records)}] scene={case['scene']} K={k}", flush=True)
            del runtime, prediction, completion, candidate
            torch.cuda.empty_cache()
    by_k = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in detailed if row["K"] == k]
        aggregate = {"count": len(subset)}
        metric_keys = [key for key in subset[0] if key.startswith("base_") or key.startswith("candidate_")]
        for key in metric_keys:
            aggregate[key] = float(np.mean([row[key] for row in subset]))
        for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1", "object_alpha"):
            aggregate[f"delta_{key}"] = aggregate[f"candidate_{key}"] - aggregate[f"base_{key}"]
        by_k[str(k)] = aggregate
    condition_by_k = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in condition_detailed if row["K"] == k]
        aggregate = {"count": len(subset)}
        metric_keys = [
            key for key in subset[0]
            if key.startswith("base_") or key.startswith("candidate_")
        ]
        for key in metric_keys:
            aggregate[key] = float(np.mean([row[key] for row in subset]))
        for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1", "object_alpha"):
            aggregate[f"delta_{key}"] = (
                aggregate[f"candidate_{key}"] - aggregate[f"base_{key}"]
            )
        condition_by_k[str(k)] = aggregate
    return by_k, detailed, condition_by_k, condition_detailed


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke_only:
        config.update(maximum_steps=2, validation_every=1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device, dtype = torch.device("cuda:0"), torch.bfloat16

    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    train_by_name = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    val_by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = [train_by_name[name] for name in selected["train"]]
    val_records = [val_by_name[name] for name in selected["validation"]]
    if args.smoke_only:
        train_records, val_records = train_records[:2], val_records[:1]
    all_records = train_records + val_records
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, all_records, load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop", long_side=518, patch_size=14,
        minimum_short_side=168,
    )
    vggt = load_vggt(args.stage2a, device)
    prior = load_adapointr(args.pointr_root, args.adapointr_checkpoint, device)

    cache_started = time.time(); train_cases, val_cases = [], []
    for split, records, destination, base_step in (
        ("train", train_records, train_cases, int(config["train_step_base"])),
        ("validation", val_records, val_cases, int(config["validation_step_base"])),
    ):
        for scene_index, record in enumerate(records):
            for k in (1, 2, 4, 8):
                step = base_step + scene_index * 4 + k
                policy = "distributed" if (scene_index + k) % 2 == 0 else "clustered"
                prepared = make_case(
                    prior, vggt, adapter, record, step, k, policy,
                    config, device, dtype,
                )
                if prepared is not None:
                    case, runtime = prepared
                    destination.append(case)
                    del runtime
                torch.cuda.empty_cache()
            print(
                f"[cache {split} {scene_index+1}/{len(records)}] "
                f"scene={record['sequence_name']} cases={len(destination)} "
                f"elapsed={time.time()-cache_started:.1f}s", flush=True,
            )
    if not train_cases or not val_cases:
        raise RuntimeError("no valid bridge cases were cached")

    model = AdaPoinTrVGGTGaussianBridge(
        geometry_dim=int(config.get("geometry_dim", 20)),
        model_dim=int(config["model_dim"]),
        slots_per_candidate=int(config["slots_per_candidate"]),
        heads=int(config["heads"]), depth=int(config["depth"]),
        maximum_offset=float(config["maximum_offset"]),
        relative_scale=bool(config.get("relative_scale", False)),
        maximum_log_scale_residual=float(
            config.get("maximum_log_scale_residual", 2.0)
        ),
        per_slot_occupancy=bool(config.get("per_slot_occupancy", False)),
    ).to(device)
    warm = torch.load(args.oracle_warm_start, map_location="cpu", weights_only=False)
    compatible = {
        name: value for name, value in warm["model"].items()
        if name in model.state_dict() and model.state_dict()[name].shape == value.shape
    }
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f"[warm-start] compatible={len(compatible)} missing={len(missing)} unexpected={len(unexpected)}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), amsgrad=True,
    )
    maximum_steps, warmup = int(config["maximum_steps"]), int(config["warmup_steps"])
    minimum_ratio = float(config["minimum_learning_rate"]) / float(config["learning_rate"])
    def factor(step):
        if step < warmup:
            return max((step + 1) / max(warmup, 1), 1e-3)
        progress = min(1.0, (step - warmup) / max(maximum_steps - warmup, 1))
        return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    order_generator = random.Random(seed)
    trace, best_score, best_event = [], float("inf"), None
    started = time.time()
    for step in range(1, maximum_steps + 1):
        if (step - 1) % len(train_cases) == 0:
            order_generator.shuffle(train_cases)
        case = train_cases[(step - 1) % len(train_cases)]
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss, metrics, _ = bridge_loss(model, case, config, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite bridge loss at step {step}")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"non-finite bridge gradient at step {step}")
        optimizer.step(); scheduler.step()
        if step == 1 or step % 25 == 0:
            print(
                f"[train {step}/{maximum_steps}] scene={case['scene']} K={case['K']} "
                f"loss={float(loss):.5f} own_p={metrics['ownership_precision']:.3f} "
                f"own_r={metrics['ownership_recall']:.3f} color={metrics['color_l1']:.4f} "
                f"scale={metrics['scale_l1']:.4f} grad={float(gradient):.3f}", flush=True,
            )
        if step % int(config["validation_every"]) == 0 or step == maximum_steps:
            by_k, rows = local_validate(model, val_cases, config, device)
            score = float(np.mean([
                value["hidden_coverage_mean"] + value["local_ot"]
                + 0.25 * value["color_l1"] + 0.10 * value["scale_l1"]
                + 0.10 * (1.0 - value["ownership_recall"])
                + 0.05 * (1.0 - value["ownership_precision"])
                for value in by_k.values()
            ]))
            event = {"step": step, "score": score, "by_k": by_k}
            trace.append(event)
            print(f"[val {step}] score={score:.6f} by_k={json.dumps(by_k)}", flush=True)
            if score < best_score:
                best_score, best_event = score, event
                torch.save({"step": step, "model": model.state_dict(), "config": config,
                            "score": score, "by_k": by_k}, args.output / "best.pt")
            torch.save({"step": step, "model": model.state_dict(), "config": config}, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")

    best = torch.load(args.output / "best.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(best["model"])
    shutil.copy2(args.output / "best.pt", args.output / "best_local.pt")

    render_steps = int(config.get("render_finetune_steps", 0))
    if args.smoke_only:
        render_steps = min(render_steps, 1)
    if render_steps > 0:
        render_optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(config["render_learning_rate"]),
            weight_decay=float(config["weight_decay"]), amsgrad=True,
        )
        render_trace = []
        k_schedule = (1, 1, 2, 2, 4, 8)
        for render_step in range(1, render_steps + 1):
            record = train_records[(render_step * 17 - 1) % len(train_records)]
            k = k_schedule[(render_step - 1) % len(k_schedule)]
            policy = "distributed" if render_step % 2 == 0 else "clustered"
            prepared = make_case(
                prior, vggt, adapter, record,
                int(config["render_step_base"]) + render_step,
                k, policy, config, device, dtype,
            )
            if prepared is None:
                continue
            case, runtime = prepared
            model.train(); render_optimizer.zero_grad(set_to_none=True)
            local_loss, local_metrics, prediction = bridge_loss(
                model, case, config, device
            )
            render_loss, render_metrics = render_finetune_loss(
                prediction, runtime, config, render_step
            )
            total = float(config["render_local_weight"]) * local_loss + render_loss
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"non-finite render fine-tune loss at step {render_step}"
                )
            total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["gradient_clip"])
            )
            if not torch.isfinite(gradient):
                raise FloatingPointError(
                    f"non-finite render fine-tune gradient at step {render_step}"
                )
            render_optimizer.step()
            row = {
                "step": render_step, "scene": case["scene"], "K": k,
                "loss": float(total.detach()), "gradient": float(gradient),
                **local_metrics, **render_metrics,
            }
            render_trace.append(row)
            if render_step == 1 or render_step % 10 == 0:
                print(
                    f"[render-train {render_step}/{render_steps}] scene={case['scene']} "
                    f"K={k} loss={row['loss']:.5f} object={row['render_object_l1']:.4f} "
                    f"dssim={row['render_object_dssim']:.4f} "
                    f"preserve={row['input_preservation']:.5f} grad={float(gradient):.3f}",
                    flush=True,
                )
            if render_step % 25 == 0 or render_step == render_steps:
                torch.save({
                    "step": render_step, "model": model.state_dict(),
                    "config": config, "phase": "render_finetune",
                }, args.output / "render_last.pt")
                (args.output / "render_train_trace.json").write_text(
                    json.dumps(render_trace, indent=2) + "\n"
                )
            del runtime, prediction
            torch.cuda.empty_cache()
        torch.save({
            "step": render_steps, "model": model.state_dict(),
            "config": config, "phase": "render_finetune",
        }, args.output / "best.pt")

    local_by_k, local_rows = local_validate(model, val_cases, config, device)
    if bool(config.get("render_validation_enabled", True)):
        render_by_k, render_rows, condition_by_k, condition_rows = render_validation(
            model, prior, vggt, adapter, val_records, config, device, dtype
        )
    else:
        render_by_k, render_rows, condition_by_k, condition_rows = {}, [], {}, []
    summary = {
        "method": "frozen_adapointr_candidates_plus_projected_vggt_features",
        "completed": True, "train_scenes": len(train_records),
        "validation_scenes": len(val_records), "train_cases": len(train_cases),
        "validation_cases": len(val_cases), "best_local": best_event,
        "render_finetune_steps": render_steps,
        "local_by_k": local_by_k, "render_by_k": render_by_k,
        "condition_render_by_k": condition_by_k,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "elapsed_seconds": time.time() - started,
        "cache_seconds": started - cache_started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
        "stage2a_frozen": True, "adapointr_frozen": True,
        "imageonly_camera_canonical": bool(
            config.get("imageonly_camera_canonical", False)
        ),
        "render_validation_enabled": bool(
            config.get("render_validation_enabled", True)
        ),
        "inference_camera_required": False,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "paired_validation.json").write_text(
        json.dumps({
            "local": local_rows, "render": render_rows,
            "condition_render": condition_rows,
        }, indent=2) + "\n"
    )
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
