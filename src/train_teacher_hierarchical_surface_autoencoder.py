#!/usr/bin/env python3
"""Train a scene-adaptive hierarchical surface Gaussian Teacher decoder."""

from __future__ import annotations

import argparse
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
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from teacher_hierarchical_surface_transformer import (
    TeacherHierarchicalSurfaceTransformer,
)
from train_teacher_latent_autoencoder import TeacherDataset, choose_records
from teacher_3d_complement import deterministic_spatial_sample
from train_teacher_sparse_voxel_autoencoder import (
    SH0,
    quaternion_to_matrix,
    voxel_targets,
)
from uco3d_real_k_adapter import load_uco3d_protocol
from uco3d.dataset_utils.utils import opencv_cameras_projection_from_uco3d


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--warm-start", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--smoke-steps", type=int, default=2)
    return parser.parse_args()


def build_model(config, device):
    return TeacherHierarchicalSurfaceTransformer(
        point_feature_dim=13,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        coarse_resolution=int(config["coarse_resolution"]),
        children_per_axis=int(config["children_per_axis"]),
        grid_extent=float(config["grid_extent"]),
        heads=int(config["heads"]),
        latent_depth=int(config["latent_depth"]),
        appearance_latent_depth=int(
            config.get("appearance_latent_depth", max(2, int(config["latent_depth"]) // 2))
        ),
        decoder_depth=int(config["decoder_depth"]),
        dense_anchor_budget=int(config.get("dense_anchor_budget", 0)),
        dense_slots_per_anchor=int(config.get("dense_slots_per_anchor", 0)),
        dense_output_count=int(config.get("dense_output_count", 0)),
        dense_min_output_count=int(config.get("dense_min_output_count", 1024)),
        dense_local_dim=int(config.get("dense_local_dim", 64)),
        dense_decoder_mode=str(config.get("dense_decoder_mode", "grid_slots")),
        surface_query_count=int(config.get("surface_query_count", 512)),
        split_levels=int(config.get("split_levels", 6)),
    ).to(device)


def pin_tensor(value):
    if isinstance(value, torch.Tensor) and value.device.type == "cpu":
        return value.contiguous().pin_memory()
    return value


@torch.no_grad()
def projected_center_visibility(
    splats,
    cameras: list,
    render_size: int,
    device: torch.device,
    cell_size: int = 4,
) -> torch.Tensor:
    """Stable centre-projection z-buffer visibility without invoking gsplat.

    Full rasterization is unnecessary for splitting a Teacher point set and
    repeatedly constructing the gsplat backend during a 7.7k-scene cache can
    terminate the process at native-code level.  This implements the same
    projected-centre/depth-cell criterion in plain PyTorch.
    """

    height = width = int(render_size)
    xyz = splats.means.float().to(device)
    opacity = torch.sigmoid(splats.opacities.flatten()).to(device)
    scale = torch.exp(splats.scales.float()).amax(dim=-1).to(device)
    grid_width = math.ceil(width / cell_size)
    grid_height = math.ceil(height / cell_size)
    image_size = torch.tensor([[height, width]], dtype=torch.int64)
    outputs = []
    for camera in cameras:
        rotation, translation, intrinsic = opencv_cameras_projection_from_uco3d(
            camera, image_size=image_size
        )
        rotation = rotation[0].to(device)
        translation = translation[0].to(device)
        intrinsic = intrinsic[0].to(device)
        camera_xyz = xyz @ rotation.T + translation
        depth = camera_xyz[:, 2]
        homogeneous = camera_xyz @ intrinsic.T
        safe_depth = depth.clamp_min(1e-8)
        x_pixel = homogeneous[:, 0] / safe_depth
        y_pixel = homogeneous[:, 1] / safe_depth
        x = torch.floor(x_pixel / cell_size).long()
        y = torch.floor(y_pixel / cell_size).long()
        valid = (
            (depth > 0.01)
            & (opacity > 0.02)
            & torch.isfinite(x_pixel)
            & torch.isfinite(y_pixel)
            & (x >= 0)
            & (x < grid_width)
            & (y >= 0)
            & (y < grid_height)
        )
        cell = y * grid_width + x
        z_buffer = torch.full(
            (grid_width * grid_height,), float("inf"), device=device
        )
        z_buffer.scatter_reduce_(
            0, cell[valid], depth[valid], reduce="amin", include_self=True
        )
        safe_cell = cell.clamp(0, grid_width * grid_height - 1)
        tolerance = torch.maximum(2.0 * scale, 0.005 * depth.clamp_min(0.0))
        outputs.append(valid & (depth <= z_buffer[safe_cell] + tolerance))
    return torch.stack(outputs)


@torch.no_grad()
def prepare_residual_teacher(
    splats,
    visible: torch.Tensor,
    maximum_points: int,
    device: torch.device,
):
    """Build input-visible features and a target containing only missing splats."""

    active = torch.isfinite(splats.means).all(dim=1)
    active &= torch.sigmoid(splats.opacities.flatten()) > 0.02
    base_indices = torch.nonzero(active & visible.cpu(), as_tuple=False)[:, 0]
    residual_indices = torch.nonzero(active & ~visible.cpu(), as_tuple=False)[:, 0]
    if base_indices.numel() < 32 or residual_indices.numel() < 32:
        return None

    # The object frame is estimated from the visible base only.  Using the full
    # Teacher here would leak hidden geometry into the inference coordinate frame.
    base_frame_indices = deterministic_spatial_sample(
        splats.means, base_indices, min(maximum_points, int(base_indices.numel()))
    )
    base_xyz = splats.means[base_frame_indices].float()
    center = base_xyz.median(dim=0).values
    radius = torch.quantile(
        torch.linalg.vector_norm(base_xyz - center, dim=1), 0.95
    ).clamp_min(1e-4)

    def features_for(indices: torch.Tensor, count: int) -> dict[str, torch.Tensor]:
        sampled = deterministic_spatial_sample(splats.means, indices, count)
        if sampled.numel() < count:
            repeats = (count + sampled.numel() - 1) // sampled.numel()
            sampled = sampled.repeat(repeats)[:count]
        xyz = ((splats.means[sampled].float() - center) / radius).clamp(-1.5, 1.5)
        log_scale = (splats.scales[sampled].float() - torch.log(radius)).clamp(-9.0, 1.0)
        opacity = torch.sigmoid(splats.opacities[sampled].float()).reshape(-1, 1)
        rgb = (0.5 + SH0 * splats.sh0[sampled].float()).clamp(0.0, 1.0)
        quaternion = F.normalize(splats.quats[sampled].float(), dim=-1, eps=1e-8)
        rotation = quaternion_to_matrix(quaternion)
        minimum_axis = torch.argmin(log_scale, dim=1)
        normal = rotation[torch.arange(rotation.shape[0]), :, minimum_axis]
        normal = F.normalize(normal, dim=-1, eps=1e-8)
        return {
            "features": torch.cat((xyz, log_scale, opacity, rgb, normal), dim=1).to(device),
            "xyz": xyz.to(device),
            "log_scale": log_scale.to(device),
            "opacity": opacity.to(device),
            "rgb": rgb.to(device),
            "quaternion": quaternion.to(device),
            "normal": normal.to(device),
        }

    return {
        "base": features_for(base_indices, maximum_points),
        "residual": features_for(residual_indices, maximum_points),
        "center": center,
        "radius": radius,
        "base_raw_count": int(base_indices.numel()),
        "residual_raw_count": int(residual_indices.numel()),
        "total_raw_count": int(active.sum()),
    }


def build_cache(dataset, records, config, label, visibility_device):
    cache = []
    cpu = torch.device("cpu")
    resolution = int(config["coarse_resolution"]) * int(config["children_per_axis"])
    started = time.perf_counter()
    condition_counts = [int(value) for value in config.get("condition_counts", [1, 2, 4, 8])]
    for index, record in enumerate(records):
        condition_count = condition_counts[index % len(condition_counts)]
        splats, cameras = dataset.load_with_condition_cameras(record, condition_count)
        if splats is None:
            print(f"[cache {label} skip] {record['sequence_name']}", flush=True)
            continue
        visibility = projected_center_visibility(
            splats,
            cameras,
            int(config.get("visibility_render_size", 196)),
            visibility_device,
            cell_size=int(config.get("visibility_cell_size", 4)),
        )
        teacher = prepare_residual_teacher(
            splats,
            visibility.any(dim=0),
            int(config["teacher_points"]),
            cpu,
        )
        if teacher is None:
            print(f"[cache {label} skip] {record['sequence_name']}", flush=True)
            continue
        base = teacher["base"]
        residual = teacher["residual"]
        targets = voxel_targets(residual, resolution, float(config["grid_extent"]))
        feature_count = int(config["teacher_points"])
        features = base["features"]
        dense_target = residual["features"]
        dense_quaternion = residual["quaternion"]
        if features.shape[0] < feature_count:
            repeats = (feature_count + features.shape[0] - 1) // features.shape[0]
            features = features.repeat(repeats, 1)[:feature_count]
            dense_target = dense_target.repeat(repeats, 1)[:feature_count]
            dense_quaternion = dense_quaternion.repeat(repeats, 1)[:feature_count]
        elif features.shape[0] > feature_count:
            selection = torch.linspace(
                0, features.shape[0] - 1, feature_count
            ).round().long()
            features = features[selection]
            dense_target = dense_target[selection]
            dense_quaternion = dense_quaternion[selection]
        cache.append({
            "scene": record["sequence_name"],
            "features": pin_tensor(features),
            "dense_target": pin_tensor(dense_target),
            "targets": {
                key: pin_tensor(value)
                for key, value in targets.items()
                if key != "occupied_count"
            },
            "dense_quaternion": pin_tensor(dense_quaternion),
            "dense_target_count": teacher["residual_raw_count"],
            "base_raw_count": teacher["base_raw_count"],
            "total_raw_count": teacher["total_raw_count"],
            "condition_count": condition_count,
            "occupied_count": int(targets["occupied_count"]),
        })
        if (index + 1) % 25 == 0 or index + 1 == len(records):
            print(
                f"[cache {label} {index + 1}/{len(records)}] usable={len(cache)}",
                flush=True,
            )
    return cache, time.perf_counter() - started


def batch_from_cache(cache, indices, device):
    rows = [cache[index] for index in indices]
    features = torch.stack([row["features"] for row in rows]).to(
        device, non_blocking=True
    )
    target_keys = rows[0]["targets"].keys()
    targets = {
        key: torch.stack([row["targets"][key] for row in rows]).to(
            device, non_blocking=True
        )
        for key in target_keys
    }
    targets["occupied_count"] = torch.tensor(
        [row["occupied_count"] for row in rows],
        device=device,
        dtype=torch.long,
    )
    targets["dense_quaternion"] = torch.stack(
        [row["dense_quaternion"] for row in rows]
    ).to(device, non_blocking=True)
    targets["dense_target_count"] = torch.tensor(
        [row["dense_target_count"] for row in rows],
        device=device,
        dtype=torch.long,
    )
    dense_target = torch.stack([row["dense_target"] for row in rows]).to(
        device, non_blocking=True
    )
    targets["base_raw_count"] = torch.tensor(
        [row["base_raw_count"] for row in rows], device=device, dtype=torch.long
    )
    targets["total_raw_count"] = torch.tensor(
        [row["total_raw_count"] for row in rows], device=device, dtype=torch.long
    )
    targets["condition_count"] = torch.tensor(
        [row["condition_count"] for row in rows], device=device, dtype=torch.long
    )
    return features, dense_target, targets, [row["scene"] for row in rows]


def balanced_focal_loss(logits, target, gamma):
    target_float = target.float()
    probability = torch.sigmoid(logits)
    probability_true = torch.where(target, probability, 1.0 - probability)
    bce = F.binary_cross_entropy_with_logits(
        logits, target_float, reduction="none"
    )
    focal = (1.0 - probability_true).pow(gamma) * bce
    positive = (
        (focal * target_float).sum(dim=1)
        / target_float.sum(dim=1).clamp_min(1.0)
    )
    negative_float = 1.0 - target_float
    negative = (
        (focal * negative_float).sum(dim=1)
        / negative_float.sum(dim=1).clamp_min(1.0)
    )
    return (0.5 * positive + 0.5 * negative).mean()


def dice_loss(logits, target):
    probability = torch.sigmoid(logits)
    target_float = target.float()
    intersection = (probability * target_float).sum(dim=1)
    denominator = probability.sum(dim=1) + target_float.sum(dim=1)
    return (1.0 - (2.0 * intersection + 1.0) / (denominator + 1.0)).mean()


def coarse_target(fine_target, fine_resolution, children_per_axis):
    fine = fine_target.float().reshape(
        fine_target.shape[0], 1, fine_resolution, fine_resolution, fine_resolution
    )
    coarse = F.max_pool3d(
        fine, children_per_axis, stride=children_per_axis
    )
    return coarse.flatten(1) > 0.5


def stable_pairwise_distance(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Euclidean distance with a finite derivative at coincident points.

    ``torch.cdist`` can return a non-finite backward value when a predicted
    Gaussian lands exactly on a Teacher Gaussian because d(sqrt(x))/dx is
    singular at zero.  The small squared-distance floor is far below the
    geometric resolution used by the losses but keeps late-training Chamfer
    gradients finite.
    """

    squared = (
        x.square().sum(dim=-1, keepdim=True)
        + y.square().sum(dim=-1)[None, :]
        - 2.0 * (x @ y.transpose(0, 1))
    ).clamp_min(0.0)
    return torch.sqrt(squared + 1e-8)


def scene_geometry(prediction, targets, batch_index, maximum=2048):
    logits = prediction["occupancy_logits"][batch_index].float()
    predicted_count = int(
        prediction["predicted_count"][batch_index]
        .detach().round().clamp(32, logits.numel()).item()
    )
    predicted_index = torch.topk(logits, predicted_count).indices
    target_index = torch.nonzero(
        targets["occupancy"][batch_index], as_tuple=False
    )[:, 0]
    if target_index.numel() > maximum:
        selection = torch.linspace(
            0, target_index.numel() - 1, maximum, device=target_index.device
        ).round().long()
        target_index = target_index[selection]
    pred_xyz = prediction["xyz"][batch_index, predicted_index].float()
    target_xyz = targets["xyz"][batch_index, target_index].float()
    # Nearest-neighbour assignment is discrete.  Do not backpropagate through
    # the full distance matrix/min operation: near coincident points can make
    # its derivative unnecessarily sharp late in training.  The matched
    # Smooth-L1 residual has bounded gradients and optimises the same local
    # correspondence while the Euclidean Chamfer remains a detached metric.
    with torch.no_grad():
        distance = stable_pairwise_distance(pred_xyz, target_xyz)
        pred_nearest, pred_match = distance.min(dim=1)
        target_nearest, target_match = distance.min(dim=0)
    matched_geometry = 0.5 * (
        F.smooth_l1_loss(pred_xyz, target_xyz[pred_match])
        + F.smooth_l1_loss(pred_xyz[target_match], target_xyz)
    )
    return {
        "loss": matched_geometry,
        "chamfer": pred_nearest.mean() + target_nearest.mean(),
        "coverage_p95": torch.quantile(target_nearest, 0.95),
        "precision_p95": torch.quantile(pred_nearest, 0.95),
        "predicted_count": predicted_count,
        "predicted_index": predicted_index,
        "target_index": target_index,
        "predicted_to_target": target_index[pred_match],
        "target_to_predicted": predicted_index[target_match],
    }


def matched_active_attribute_losses(prediction, targets, geometry_rows):
    scale_rows = []
    opacity_rows = []
    color_rows = []
    normal_rows = []
    quaternion_rows = []
    density_rows = []
    for batch_index, row in enumerate(geometry_rows):
        predicted_index = row["predicted_index"]
        target_index = row["target_index"]
        predicted_to_target = row["predicted_to_target"]
        target_to_predicted = row["target_to_predicted"]

        def bidirectional_l1(key):
            forward = F.l1_loss(
                prediction[key][batch_index, predicted_index].float(),
                targets[key][batch_index, predicted_to_target].float(),
            )
            backward = F.l1_loss(
                prediction[key][batch_index, target_to_predicted].float(),
                targets[key][batch_index, target_index].float(),
            )
            return 0.5 * (forward + backward)

        def bidirectional_direction(key):
            forward = 1.0 - torch.abs(
                (
                    prediction[key][batch_index, predicted_index].float()
                    * targets[key][batch_index, predicted_to_target].float()
                ).sum(dim=-1)
            ).mean()
            backward = 1.0 - torch.abs(
                (
                    prediction[key][batch_index, target_to_predicted].float()
                    * targets[key][batch_index, target_index].float()
                ).sum(dim=-1)
            ).mean()
            return 0.5 * (forward + backward)

        scale_rows.append(bidirectional_l1("log_scale"))
        opacity_rows.append(bidirectional_l1("opacity"))
        color_rows.append(bidirectional_l1("rgb"))
        density_rows.append(bidirectional_l1("density"))
        normal_rows.append(bidirectional_direction("normal"))
        quaternion_rows.append(bidirectional_direction("quaternion"))
    return {
        "scale": torch.stack(scale_rows).mean(),
        "opacity": torch.stack(opacity_rows).mean(),
        "color": torch.stack(color_rows).mean(),
        "normal": torch.stack(normal_rows).mean(),
        "quaternion": torch.stack(quaternion_rows).mean(),
        "density": torch.stack(density_rows).mean(),
    }


def dense_surface_losses(prediction, dense_target, target_quaternion, maximum=1024):
    """Bidirectionally match dense decoded Gaussians to sampled Teacher splats."""

    metric_rows = []
    for batch_index in range(dense_target.shape[0]):
        valid_index = torch.nonzero(
            prediction["dense_valid_mask"][batch_index], as_tuple=False
        )[:, 0]
        predicted_count = int(valid_index.numel())
        if predicted_count == 0:
            # Keep one differentiable candidate for geometric supervision while
            # the separate zero-completion gate learns whether inference should
            # emit anything at all.
            valid_index = torch.zeros(
                1, device=dense_target.device, dtype=torch.long
            )
            predicted_count = 1
        target_count = dense_target.shape[1]
        pred_position = torch.linspace(
            0, predicted_count - 1, min(maximum, predicted_count),
            device=dense_target.device,
        ).round().long()
        pred_pick = valid_index[pred_position]
        target_pick = torch.linspace(
            0, target_count - 1, min(maximum, target_count),
            device=dense_target.device,
        ).round().long()
        pred_xyz = prediction["dense_xyz"][batch_index, pred_pick].float()
        truth = dense_target[batch_index, target_pick].float()
        truth_xyz = truth[:, :3]
        with torch.no_grad():
            distance = stable_pairwise_distance(pred_xyz, truth_xyz)
            pred_nearest, pred_match = distance.min(dim=1)
            target_nearest, target_match = distance.min(dim=0)
        matched_geometry = 0.5 * (
            F.smooth_l1_loss(pred_xyz, truth_xyz[pred_match])
            + F.smooth_l1_loss(pred_xyz[target_match], truth_xyz)
        )

        def bidirectional_l1(predicted, target):
            forward = F.l1_loss(predicted, target[pred_match])
            backward = F.l1_loss(predicted[target_match], target)
            return 0.5 * (forward + backward)

        def bidirectional_direction(predicted, target):
            forward = 1.0 - torch.abs(
                (predicted * target[pred_match]).sum(dim=-1)
            ).mean()
            backward = 1.0 - torch.abs(
                (predicted[target_match] * target).sum(dim=-1)
            ).mean()
            return 0.5 * (forward + backward)

        quaternion_truth = target_quaternion[batch_index, target_pick].float()
        metric_rows.append({
            "geometry": matched_geometry,
            "chamfer": pred_nearest.mean() + target_nearest.mean(),
            "coverage_p95": torch.quantile(target_nearest, 0.95),
            "precision_p95": torch.quantile(pred_nearest, 0.95),
            "scale": bidirectional_l1(
                prediction["dense_log_scale"][batch_index, pred_pick].float(),
                truth[:, 3:6],
            ),
            "opacity": bidirectional_l1(
                prediction["dense_opacity"][batch_index, pred_pick].float(),
                truth[:, 6:7],
            ),
            "color": bidirectional_l1(
                prediction["dense_rgb"][batch_index, pred_pick].float(),
                truth[:, 7:10],
            ),
            "normal": bidirectional_direction(
                prediction["dense_normal"][batch_index, pred_pick].float(),
                truth[:, 10:13],
            ),
            "quaternion": bidirectional_direction(
                prediction["dense_quaternion"][batch_index, pred_pick].float(),
                quaternion_truth,
            ),
        })
    return {
        key: torch.stack([row[key] for row in metric_rows]).mean()
        for key in metric_rows[0]
    }


def canonical_cameras(device, dtype, size):
    rotations = torch.tensor(
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
            [[0, 1, 0], [0, 0, 1], [1, 0, 0]],
        ],
        device=device,
        dtype=dtype,
    )
    viewmats = torch.eye(4, device=device, dtype=dtype)[None].repeat(3, 1, 1)
    viewmats[:, :3, :3] = rotations
    viewmats[:, 2, 3] = 4.0
    focal = 0.78 * float(size)
    intrinsics = torch.tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]],
        device=device,
        dtype=dtype,
    )[None].repeat(3, 1, 1)
    return viewmats, intrinsics


def image_dssim(prediction, target):
    prediction = prediction.permute(0, 3, 1, 2)
    target = target.permute(0, 3, 1, 2)
    mu_x = F.avg_pool2d(prediction, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)
    sigma_x = F.avg_pool2d(prediction * prediction, 3, 1, 1) - mu_x.square()
    sigma_y = F.avg_pool2d(target * target, 3, 1, 1) - mu_y.square()
    sigma_xy = F.avg_pool2d(prediction * target, 3, 1, 1) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    return 0.5 * (1.0 - ssim.mean())


def canonical_render_losses(
    prediction, dense_target, target_quaternion, target_count, config
):
    """Differentiable RGB/alpha distillation in three canonical 3D views."""

    from gsplat import rasterization

    size = int(config.get("render_distill_size", 64))
    viewmats, intrinsics = canonical_cameras(
        dense_target.device, torch.float32, size
    )
    # One scene per optimizer step is enough to regularise rendering while
    # keeping the A6000 busy with the full point-set batch.
    target = dense_target[0].float()
    teacher_multiplicity = (
        target_count[0].float() / float(target.shape[0])
    ).clamp_min(1.0)
    teacher_opacity = 1.0 - torch.pow(
        1.0 - target[:, 6].clamp(1e-5, 1.0 - 1e-5),
        teacher_multiplicity,
    )
    with torch.no_grad():
        teacher_rgb, teacher_alpha, _ = rasterization(
            means=target[:, :3],
            quats=target_quaternion[0].float(),
            scales=torch.exp(target[:, 3:6]).clamp(1e-5, 2.0),
            opacities=teacher_opacity,
            colors=target[:, 7:10].clamp(0, 1),
            viewmats=viewmats,
            Ks=intrinsics,
            width=size,
            height=size,
            sh_degree=None,
            near_plane=0.01,
            far_plane=20.0,
        )
    valid = prediction["dense_valid_mask"][0]
    if not bool(valid.any()):
        valid = valid.clone()
        valid[0] = True
    rendered_rgb, rendered_alpha, _ = rasterization(
        # gsplat covariance gradients can become non-finite around nearly
        # singular projected ellipses. Geometry already has direct Chamfer,
        # scale and quaternion supervision, so render distillation is used for
        # the stable appearance/opacity path only.
        means=prediction["dense_xyz"][0, valid].float().detach(),
        quats=prediction["dense_quaternion"][0, valid].float().detach(),
        scales=torch.exp(
            prediction["dense_log_scale"][0, valid].float().detach()
        ).clamp(1e-5, 2.0),
        opacities=prediction["dense_opacity"][0, valid, 0]
        .float()
        .clamp(1e-5, 1.0 - 1e-5),
        colors=prediction["dense_rgb"][0, valid].float().clamp(0, 1),
        viewmats=viewmats,
        Ks=intrinsics,
        width=size,
        height=size,
        sh_degree=None,
        near_plane=0.01,
        far_plane=20.0,
    )
    rgb_l1 = F.l1_loss(rendered_rgb[..., :3], teacher_rgb[..., :3])
    alpha_l1 = F.l1_loss(rendered_alpha, teacher_alpha)
    dssim = image_dssim(rendered_rgb[..., :3], teacher_rgb[..., :3])
    return {
        "rgb": rgb_l1,
        "alpha": alpha_l1,
        "dssim": dssim,
    }


def training_loss(
    prediction,
    targets,
    config,
    dense_target=None,
    enable_render_distillation=False,
):
    fine_logits = prediction["occupancy_logits"].float()
    occupied = targets["occupancy"]
    fine_resolution = int(config["coarse_resolution"]) * int(
        config["children_per_axis"]
    )
    coarse = coarse_target(
        occupied, fine_resolution, int(config["children_per_axis"])
    )
    gamma = float(config["focal_gamma"])
    fine_focal = balanced_focal_loss(fine_logits, occupied, gamma)
    fine_dice = dice_loss(fine_logits, occupied)
    coarse_logits = prediction["coarse_occupancy_logits"].float()
    coarse_focal = balanced_focal_loss(coarse_logits, coarse, gamma)
    coarse_dice = dice_loss(coarse_logits, coarse)
    target_log_count = torch.log1p(targets["occupied_count"].float())
    count = F.smooth_l1_loss(
        prediction["predicted_log_count"].float(), target_log_count
    )

    xyz = F.smooth_l1_loss(
        prediction["xyz"][occupied].float(), targets["xyz"][occupied]
    )
    scale = F.smooth_l1_loss(
        prediction["log_scale"][occupied].float(),
        targets["log_scale"][occupied],
    )
    opacity = F.l1_loss(
        prediction["opacity"][occupied].float(), targets["opacity"][occupied]
    )
    color = F.l1_loss(
        prediction["rgb"][occupied].float(), targets["rgb"][occupied]
    )
    normal = 1.0 - torch.abs(
        (
            prediction["normal"][occupied].float()
            * targets["normal"][occupied]
        ).sum(dim=1)
    ).mean()
    quaternion = 1.0 - torch.abs(
        (
            prediction["quaternion"][occupied].float()
            * targets["quaternion"][occupied]
        ).sum(dim=1)
    ).mean()
    density = F.l1_loss(
        prediction["density"][occupied].float(), targets["density"][occupied]
    )

    geometry_rows = [
        scene_geometry(prediction, targets, batch_index)
        for batch_index in range(fine_logits.shape[0])
    ]
    geometry = torch.stack([row["loss"] for row in geometry_rows]).mean()
    active = matched_active_attribute_losses(prediction, targets, geometry_rows)
    dense = None
    dense_count = None
    dense_presence = None
    rendered = None
    if "dense_xyz" in prediction and dense_target is not None:
        dense = dense_surface_losses(
            prediction,
            dense_target,
            targets["dense_quaternion"],
            maximum=int(config.get("dense_match_points", 1024)),
        )
        dense_count_target = targets["dense_target_count"].float().clamp(
            min=0.0,
            max=float(config.get("dense_output_count", 32768)),
        )
        zero_threshold = float(config.get("dense_zero_gate_threshold", 32))
        dense_presence_target = (dense_count_target > zero_threshold).float()
        if "dense_presence_logit" in prediction:
            dense_presence = F.binary_cross_entropy_with_logits(
                prediction["dense_presence_logit"].float(),
                dense_presence_target,
            )
        present = dense_presence_target > 0.5
        if bool(present.any()):
            dense_count = F.smooth_l1_loss(
                prediction["dense_predicted_log_count"][present].float(),
                torch.log1p(dense_count_target[present]),
            )
        else:
            dense_count = prediction["dense_predicted_log_count"].sum() * 0.0
        if enable_render_distillation:
            rendered = canonical_render_losses(
                prediction,
                dense_target,
                targets["dense_quaternion"],
                dense_count_target,
                config,
            )
    loss = (
        float(config["fine_focal_weight"]) * fine_focal
        + float(config["fine_dice_weight"]) * fine_dice
        + float(config["coarse_focal_weight"]) * coarse_focal
        + float(config["coarse_dice_weight"]) * coarse_dice
        + float(config["count_weight"]) * count
        + float(config["geometry_weight"]) * geometry
        + float(config["xyz_weight"]) * xyz
        + float(config["scale_weight"]) * scale
        + float(config["opacity_weight"]) * opacity
        + float(config["color_weight"]) * color
        + float(config["normal_weight"]) * normal
        + float(config["quaternion_weight"]) * quaternion
        + float(config["density_weight"]) * density
        + float(config.get("active_scale_weight", 0.0)) * active["scale"]
        + float(config.get("active_opacity_weight", 0.0)) * active["opacity"]
        + float(config.get("active_color_weight", 0.0)) * active["color"]
        + float(config.get("active_normal_weight", 0.0)) * active["normal"]
        + float(config.get("active_quaternion_weight", 0.0)) * active["quaternion"]
        + float(config.get("active_density_weight", 0.0)) * active["density"]
    )
    if dense is not None:
        loss = (
            loss
            + float(config.get("dense_geometry_weight", 0.0)) * dense["geometry"]
            + float(config.get("dense_scale_weight", 0.0)) * dense["scale"]
            + float(config.get("dense_opacity_weight", 0.0)) * dense["opacity"]
            + float(config.get("dense_color_weight", 0.0)) * dense["color"]
            + float(config.get("dense_normal_weight", 0.0)) * dense["normal"]
            + float(config.get("dense_quaternion_weight", 0.0)) * dense["quaternion"]
            + float(config.get("dense_count_weight", 0.0)) * dense_count
        )
        if dense_presence is not None:
            loss = loss + float(config.get("dense_zero_gate_weight", 0.1)) * dense_presence
    if rendered is not None:
        loss = (
            loss
            + float(config.get("render_rgb_weight", 0.0)) * rendered["rgb"]
            + float(config.get("render_alpha_weight", 0.0)) * rendered["alpha"]
            + float(config.get("render_dssim_weight", 0.0)) * rendered["dssim"]
        )

    with torch.no_grad():
        ious = []
        spatial_ious = []
        count_ratios = []
        for batch_index, row in enumerate(geometry_rows):
            selected = torch.zeros_like(occupied[batch_index])
            selected[row["predicted_index"]] = True
            intersection = (selected & occupied[batch_index]).sum().float()
            union = (selected | occupied[batch_index]).sum().clamp_min(1).float()
            ious.append(intersection / union)
            selected_xyz = prediction["xyz"][
                batch_index, row["predicted_index"]
            ].float()
            extent = float(config["grid_extent"])
            coordinates = torch.floor(
                (selected_xyz + extent) / (2.0 * extent) * fine_resolution
            ).long().clamp(0, fine_resolution - 1)
            linear = (
                coordinates[:, 0] * fine_resolution * fine_resolution
                + coordinates[:, 1] * fine_resolution
                + coordinates[:, 2]
            )
            spatial_selected = torch.zeros_like(occupied[batch_index])
            spatial_selected[linear] = True
            spatial_intersection = (
                spatial_selected & occupied[batch_index]
            ).sum().float()
            spatial_union = (
                spatial_selected | occupied[batch_index]
            ).sum().clamp_min(1).float()
            spatial_ious.append(spatial_intersection / spatial_union)
            count_ratios.append(
                row["predicted_count"]
                / max(1, int(targets["occupied_count"][batch_index]))
            )
    metrics = {
        "loss": float(loss.detach()),
        "fine_focal": float(fine_focal.detach()),
        "fine_dice": float(fine_dice.detach()),
        "coarse_focal": float(coarse_focal.detach()),
        "coarse_dice": float(coarse_dice.detach()),
        "count_loss": float(count.detach()),
        "occupancy_iou": float(torch.stack(ious).mean()),
        "spatial_occupancy_iou": float(torch.stack(spatial_ious).mean()),
        "index_spatial_iou_gap": float(
            torch.abs(torch.stack(ious) - torch.stack(spatial_ious)).max()
        ),
        "xyz_l1": float(xyz.detach()),
        "scale_l1": float(scale.detach()),
        "opacity_l1": float(opacity.detach()),
        "color_l1": float(color.detach()),
        "normal_loss": float(normal.detach()),
        "quaternion_loss": float(quaternion.detach()),
        "density_l1": float(density.detach()),
        "active_scale_l1": float(active["scale"].detach()),
        "active_opacity_l1": float(active["opacity"].detach()),
        "active_color_l1": float(active["color"].detach()),
        "active_normal_loss": float(active["normal"].detach()),
        "active_quaternion_loss": float(active["quaternion"].detach()),
        "active_density_l1": float(active["density"].detach()),
        "chamfer": float(torch.stack([row["chamfer"] for row in geometry_rows]).mean().detach()),
        "coverage_p95": float(torch.stack([row["coverage_p95"] for row in geometry_rows]).mean().detach()),
        "precision_p95": float(torch.stack([row["precision_p95"] for row in geometry_rows]).mean().detach()),
        "occupied_voxels": float(targets["occupied_count"].float().mean()),
        "predicted_occupied_voxels": float(np.mean([row["predicted_count"] for row in geometry_rows])),
        "count_ratio": float(np.mean(count_ratios)),
    }
    if dense is not None:
        predicted_dense_count = prediction["dense_valid_mask"].sum(dim=1).float()
        target_dense_count = targets["dense_target_count"].float().clamp(
            min=0.0,
            max=float(config.get("dense_output_count", 32768)),
        )
        active_anchor_rows = []
        mean_clone_rows = []
        max_clone_rows = []
        for batch_index in range(prediction["dense_valid_mask"].shape[0]):
            anchor = prediction["dense_anchor_index"][batch_index][
                prediction["dense_valid_mask"][batch_index]
            ]
            if anchor.numel():
                _, clone_counts = torch.unique(anchor, return_counts=True)
                active_anchor_rows.append(float(clone_counts.numel()))
                mean_clone_rows.append(float(clone_counts.float().mean()))
                max_clone_rows.append(float(clone_counts.max()))
            else:
                active_anchor_rows.append(0.0)
                mean_clone_rows.append(0.0)
                max_clone_rows.append(0.0)
        metrics.update({
            "dense_chamfer": float(dense["chamfer"].detach()),
            "dense_coverage_p95": float(dense["coverage_p95"].detach()),
            "dense_precision_p95": float(dense["precision_p95"].detach()),
            "dense_scale_l1": float(dense["scale"].detach()),
            "dense_opacity_l1": float(dense["opacity"].detach()),
            "dense_color_l1": float(dense["color"].detach()),
            "dense_normal_loss": float(dense["normal"].detach()),
            "dense_quaternion_loss": float(dense["quaternion"].detach()),
            "dense_count_loss": float(dense_count.detach()),
            "dense_zero_gate_loss": float(dense_presence.detach()) if dense_presence is not None else 0.0,
            "dense_presence_probability": float(
                prediction.get(
                    "dense_presence_probability",
                    torch.ones_like(predicted_dense_count),
                ).float().mean()
            ),
            "dense_output_count": float(predicted_dense_count.mean()),
            "dense_target_count": float(target_dense_count.mean()),
            "dense_count_ratio": float(
                (predicted_dense_count / target_dense_count.clamp_min(1.0)).mean()
            ),
            "dense_active_anchors": float(np.mean(active_anchor_rows)),
            "dense_mean_clones_per_anchor": float(np.mean(mean_clone_rows)),
            "dense_max_clones_per_anchor": float(np.mean(max_clone_rows)),
        })
        if "dense_split_level" in prediction:
            split_levels = []
            for batch_index in range(prediction["dense_valid_mask"].shape[0]):
                valid = prediction["dense_valid_mask"][batch_index]
                if bool(valid.any()):
                    split_levels.append(
                        prediction["dense_split_level"][batch_index, valid].float().mean()
                    )
            metrics["dense_mean_split_level"] = float(
                torch.stack(split_levels).mean()
            ) if split_levels else 0.0
    metrics.update({
        "render_rgb_l1": float(rendered["rgb"].detach()) if rendered is not None else 0.0,
        "render_alpha_l1": float(rendered["alpha"].detach()) if rendered is not None else 0.0,
        "render_dssim": float(rendered["dssim"].detach()) if rendered is not None else 0.0,
        "render_distillation_active": float(rendered is not None),
    })
    return loss, metrics


def aggregate(rows):
    if not rows:
        return {}
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    train_records = choose_records(
        protocol["train_scenes"], int(config["train_scenes"])
    )
    validation_records = choose_records(
        protocol["validation_scenes"], int(config["validation_scenes"])
    )
    if args.smoke_only:
        train_records = train_records[:8]
        validation_records = validation_records[:2]
        config["steps"] = int(args.smoke_steps)
        config["batch_size"] = 2

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    dataset = TeacherDataset(
        args.uco3d_root, train_records + validation_records
    )
    visibility_device = torch.device("cuda:0")
    train_cache, train_cache_seconds = build_cache(
        dataset, train_records, config, "train", visibility_device
    )
    validation_cache, validation_cache_seconds = build_cache(
        dataset, validation_records, config, "validation", visibility_device
    )
    if not train_cache or not validation_cache:
        raise RuntimeError("Teacher cache is empty")

    if config.get("dense_output_count") == "auto":
        residual_counts = np.asarray(
            [row["dense_target_count"] for row in train_cache], dtype=np.float64
        )
        quantile = float(config.get("dense_capacity_quantile", 0.995))
        margin = float(config.get("dense_capacity_margin", 1.10))
        hard_maximum = int(config.get("dense_capacity_hard_maximum", 65536))
        if config.get("dense_decoder_mode") == "surface_split":
            candidate_maximum = int(config.get("surface_query_count", 512)) * (
                2 ** (int(config.get("split_levels", 6)) + 1) - 1
            )
        else:
            candidate_maximum = (
                int(config["dense_anchor_budget"])
                * int(config["dense_slots_per_anchor"])
            )
        empirical = float(np.quantile(residual_counts, quantile)) * margin
        capacity = int(math.ceil(empirical / 1024.0) * 1024)
        capacity = min(max(capacity, 1024), hard_maximum, candidate_maximum)
        config["dense_output_count"] = capacity
        truncated_fraction = float((residual_counts > capacity).mean())
        print(
            f"[capacity] quantile={quantile:.4f} margin={margin:.3f} "
            f"auto_capacity={capacity} residual_min={residual_counts.min():.0f} "
            f"median={np.median(residual_counts):.0f} "
            f"p995={np.quantile(residual_counts, 0.995):.0f} "
            f"max={residual_counts.max():.0f} truncated={truncated_fraction:.6f}",
            flush=True,
        )
        (args.output / "config.json").write_text(
            json.dumps(config, indent=2) + "\n"
        )
    else:
        capacity = int(config["dense_output_count"])
        truncated_fraction = float(
            np.mean([row["dense_target_count"] > capacity for row in train_cache])
        )

    device = torch.device("cuda:0")
    dtype = (
        torch.bfloat16
        if torch.cuda.get_device_capability(device)[0] >= 8
        else torch.float16
    )
    model = build_model(config, device)
    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
            fused=True,
        )
    except TypeError:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(config["learning_rate"]),
            weight_decay=float(config["weight_decay"]),
        )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trace = []
    start_step = 0
    if args.warm_start:
        checkpoint = torch.load(
            args.warm_start, map_location="cpu", weights_only=False
        )
        missing, unexpected = model.load_state_dict(
            checkpoint["model"], strict=False
        )
        print(
            f"[warm-start] {args.warm_start} missing={len(missing)} "
            f"unexpected={len(unexpected)}",
            flush=True,
        )
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        trace = checkpoint.get("trace", [])
        start_step = int(checkpoint["step"])
        if "resume_learning_rate" in config:
            for parameter_group in optimizer.param_groups:
                parameter_group["lr"] = float(config["resume_learning_rate"])
            print(
                f"[resume] step={start_step} "
                f"lr={float(config['resume_learning_rate']):.8f}",
                flush=True,
            )

    order = np.random.default_rng(seed).permutation(len(train_cache))
    batch_size = int(config["batch_size"])
    steps = int(config["steps"])
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    processed_scenes = start_step * batch_size
    total_nonfinite_skips = 0
    consecutive_nonfinite_skips = 0
    model.train()
    for step in range(start_step, steps):
        positions = [
            int(order[(step * batch_size + offset) % len(order)])
            for offset in range(batch_size)
        ]
        features, dense_target, targets, scenes = batch_from_cache(
            train_cache, positions, device
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(features)
        render_every = max(1, int(config.get("render_loss_every", 1)))
        loss, metrics = training_loss(
            prediction,
            targets,
            config,
            dense_target=dense_target,
            enable_render_distillation=(step % render_every == 0),
        )
        if not torch.isfinite(loss):
            total_nonfinite_skips += 1
            consecutive_nonfinite_skips += 1
            print(
                f"[train-skip {step + 1}/{steps}] non-finite loss "
                f"total={total_nonfinite_skips} "
                f"consecutive={consecutive_nonfinite_skips}",
                flush=True,
            )
            optimizer.zero_grad(set_to_none=True)
            if consecutive_nonfinite_skips >= int(
                config.get("maximum_consecutive_nonfinite_skips", 3)
            ):
                raise RuntimeError("repeated non-finite training loss")
            continue
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip"])
        )
        if not torch.isfinite(grad_norm):
            total_nonfinite_skips += 1
            consecutive_nonfinite_skips += 1
            bad = [
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None
                and not torch.isfinite(parameter.grad).all()
            ]
            print(
                f"[train-skip {step + 1}/{steps}] non-finite gradient "
                f"total={total_nonfinite_skips} "
                f"consecutive={consecutive_nonfinite_skips} "
                f"parameters={bad[:8]}",
                flush=True,
            )
            optimizer.zero_grad(set_to_none=True)
            if consecutive_nonfinite_skips >= int(
                config.get("maximum_consecutive_nonfinite_skips", 3)
            ):
                raise RuntimeError("repeated non-finite gradients")
            continue
        optimizer.step()
        consecutive_nonfinite_skips = 0
        processed_scenes += batch_size
        row = {
            "step": step + 1,
            "scenes": scenes,
            "grad_norm": float(grad_norm),
            "condition_count": float(targets["condition_count"].float().mean()),
            "base_raw_count": float(targets["base_raw_count"].float().mean()),
            "residual_raw_count": float(targets["dense_target_count"].float().mean()),
            **metrics,
        }
        trace.append(row)
        if step < 5 or (step + 1) % 10 == 0 or step + 1 == steps:
            print(
                f"[train {step + 1}/{steps}] batch={batch_size} "
                f"loss={row['loss']:.4f} iou={row['occupancy_iou']:.3f} "
                f"siou={row['spatial_occupancy_iou']:.3f} "
                f"chamfer={row['chamfer']:.4f} cov={row['coverage_p95']:.4f} "
                f"prec={row['precision_p95']:.4f} count_ratio={row['count_ratio']:.3f} "
                f"dense_ch={row.get('dense_chamfer', 0.0):.4f} "
                f"dense_n={row.get('dense_output_count', 0.0):.0f} "
                f"base_n={row.get('base_raw_count', 0.0):.0f} "
                f"missing_n={row.get('residual_raw_count', 0.0):.0f} "
                f"gate={row.get('dense_presence_probability', 1.0):.3f} "
                f"split={row.get('dense_mean_split_level', 0.0):.2f} "
                f"render_rgb={row.get('render_rgb_l1', 0.0):.4f} "
                f"grad={row['grad_norm']:.2f}",
                flush=True,
            )
        if (step + 1) % int(config["checkpoint_every"]) == 0 or step + 1 == steps:
            torch.save(
                {
                    "step": step + 1,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "trace": trace,
                    "config": config,
                },
                args.output / "last.pt",
            )
            (args.output / "train_trace.json").write_text(
                json.dumps(trace, indent=2) + "\n"
            )

    train_seconds = time.perf_counter() - started
    model.eval()
    validation_rows = []
    for index, cached in enumerate(validation_cache):
        features, dense_target, targets, scenes = batch_from_cache(
            validation_cache, [index], device
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(features)
        _, metrics = training_loss(
            prediction,
            targets,
            config,
            dense_target=dense_target,
            enable_render_distillation=True,
        )
        row = {"scene": scenes[0], **metrics}
        validation_rows.append(row)
        print(
            f"[val {index + 1}/{len(validation_cache)}] scene={row['scene']} "
            f"iou={row['occupancy_iou']:.3f} chamfer={row['chamfer']:.4f} "
            f"siou={row['spatial_occupancy_iou']:.3f} "
            f"cov={row['coverage_p95']:.4f} prec={row['precision_p95']:.4f} "
            f"count_ratio={row['count_ratio']:.3f} "
            f"dense_ch={row.get('dense_chamfer', 0.0):.4f} "
            f"dense_n={row.get('dense_output_count', 0.0):.0f} "
            f"gate={row.get('dense_presence_probability', 1.0):.3f} "
            f"split={row.get('dense_mean_split_level', 0.0):.2f} "
            f"render_rgb={row.get('render_rgb_l1', 0.0):.4f}",
            flush=True,
        )

    validation = {
        "protocol": config.get(
            "protocol_name", "uco3d_teacher_hierarchical_surface_anchor_v4"
        ),
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "rows": validation_rows,
        "aggregate": aggregate(validation_rows),
    }
    (args.output / "paired_validation.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    summary = {
        "stage": config.get(
            "stage_name", "teacher_hierarchical_surface_anchor_gate_v4"
        ),
        "completed": True,
        "steps": steps,
        "batch_size": batch_size,
        "processed_training_scenes": processed_scenes,
        "train_scenes": len(train_cache),
        "validation_scenes": len(validation_rows),
        "parameter_count": parameter_count,
        "coarse_resolution": int(config["coarse_resolution"]),
        "fine_resolution": int(config["coarse_resolution"])
        * int(config["children_per_axis"]),
        "cache_seconds": train_cache_seconds + validation_cache_seconds,
        "train_seconds": train_seconds,
        "scenes_per_second": processed_scenes / max(train_seconds, 1e-6),
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
        "adaptive_completion_capacity": int(config["dense_output_count"]),
        "capacity_truncated_train_fraction": truncated_fraction,
        "total_nonfinite_skips_after_resume": total_nonfinite_skips,
        "aggregate": validation["aggregate"],
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
