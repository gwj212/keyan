#!/usr/bin/env python3
"""Train anisotropic VGGT-G completion from real K-view inputs only.

This pipeline intentionally does not instantiate MVGen and does not create
generated image slots. Ground-truth masks are used only for target-view loss
and reporting; foreground support, joint centre, axes, and extents are inferred
from VGGT-G predictions on the real condition images.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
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
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR), "/root/vggt", "/root/genvggt360/vendor"]

from completion_head import (
    ObjectFrame,
    ObjectCompletionHead,
    append_completion,
    estimate_anisotropic_frame,
    predicted_foreground_probability,
)
from gaussian_render_helpers import (
    aggregate,
    gate_projected_visibility,
    prepare_cameras,
    rasterize,
    rp,
    view_metrics,
)
from co3d_geometry_helpers import (
    angular_distance,
    balanced_validation_records,
    camera_directions,
    farthest_subset,
    load_scene_views,
    object_masks,
    pad_w2c,
    valid_canvas_mask,
)
from train_geodiff_vggt_stage1 import scene_gaussians
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path, default=PROJECT / "configs/anisotropic_real40.json"
    )
    parser.add_argument(
        "--protocol", type=Path,
        default=Path("/root/genvggt360/legacy/co3d_protocol.json"),
    )
    parser.add_argument(
        "--stage2a", type=Path,
        default=Path("/root/genvggt360/outputs/stage2a_full_v4/best.pt"),
    )
    parser.add_argument(
        "--initial-head", type=Path,
        default=PROJECT / "outputs/p0d_soft_visibility_v1/completion_head.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--train-scenes", type=int)
    parser.add_argument("--validation-scenes", type=int)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


class GeometryTokenCapture:
    def __init__(self):
        self.tokens = None

    def hook(self, module, inputs, output):
        result, patch_start = output
        self.tokens = result[23][:, :, patch_start:].detach()


def forward_real_k(model, images, device, dtype):
    capture = GeometryTokenCapture()
    handle = model.aggregator.register_forward_hook(capture.hook)
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        prediction = model(images[None].to(device))
    handle.remove()
    if capture.tokens is None:
        raise RuntimeError("VGGT layer-23 patch tokens were not captured")
    # Clone outside inference_mode: the completion head must backpropagate
    # through its own use of these fixed values.
    tokens = capture.tokens.float().clone()
    return prediction, tokens


def select_view_sets(record, protocol, step, k, target_count, max_cost, policy):
    views = load_scene_views(record, protocol)
    eligible = [view for view in views if view["mapping_cost"] <= max_cost]
    required = k + target_count
    if len(eligible) < required:
        eligible = sorted(views, key=lambda item: item["mapping_cost"])
    if len(eligible) < required:
        raise RuntimeError(f"{record['scene']} has {len(eligible)} views, need {required}")
    directions = camera_directions(eligible)
    distance = angular_distance(directions)
    rng = random.Random(f"real-k:{record['scene']}:{step}:{protocol['seed']}")
    selected = farthest_subset(distance, required, rng.randrange(len(eligible)))
    target_indices = selected[-target_count:]
    pool = selected[:-target_count]
    if policy == "clustered":
        seed = pool[0]
        condition_order = sorted(pool, key=lambda index: distance[seed, index])
    else:
        local = distance[np.ix_(pool, pool)]
        order = farthest_subset(local, len(pool), 0)
        condition_order = [pool[index] for index in order]
    conditions = [eligible[index] for index in condition_order[:k]]
    targets = [eligible[index] for index in target_indices]
    orbit = [eligible[index] for index in selected]
    return conditions, targets, orbit


def load_real_sample(record, protocol, step, k, config, policy):
    conditions, targets, orbit = select_view_sets(
        record, protocol, step, k, int(config["target_views"]),
        float(config["max_view_mapping_cost"]), policy,
    )
    condition_images = load_and_preprocess_images(
        [view["image"] for view in conditions], mode="pad"
    )
    target_images = load_and_preprocess_images(
        [view["image"] for view in targets], mode="pad"
    )
    return {
        "scene": record["scene"],
        "input": condition_images,
        "condition_gt": condition_images,
        "condition_mask": object_masks(conditions),
        "target_gt": target_images,
        "target_mask": object_masks(targets),
        "valid": valid_canvas_mask(conditions),
        "condition_views": conditions,
        "target_views": targets,
        "orbit_views": orbit,
        "policy": policy,
        "condition_count": k,
    }


def dataset_cameras(views, canvas: int | tuple[int, int] = 518):
    extrinsics, intrinsics = [], []
    rectangular = not isinstance(canvas, int)
    if rectangular:
        canvas_height, canvas_width = int(canvas[0]), int(canvas[1])
    for view in views:
        extrinsics.append(pad_w2c(view["extrinsic"])[:3])
        intrinsic = np.asarray(view["intrinsic"], dtype=np.float32).copy()
        width, height = int(view["width"]), int(view["height"])
        if rectangular:
            intrinsic[0] *= canvas_width / width
            intrinsic[1] *= canvas_height / height
        else:
            if width >= height:
                resized_width = canvas
                resized_height = round(height * canvas / width / 14) * 14
            else:
                resized_height = canvas
                resized_width = round(width * canvas / height / 14) * 14
            intrinsic[0] *= resized_width / width
            intrinsic[1] *= resized_height / height
            intrinsic[0, 2] += (canvas - resized_width) // 2
            intrinsic[1, 2] += (canvas - resized_height) // 2
        intrinsics.append(intrinsic)
    return (
        torch.tensor(np.stack(extrinsics), dtype=torch.float32),
        torch.tensor(np.stack(intrinsics), dtype=torch.float32),
    )


def camera_centres(extrinsics):
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    return -(rotation.transpose(1, 2) @ translation[..., None]).squeeze(-1)


def camera_look_at_centre(extrinsics):
    """Least-squares intersection of camera optical axes in world space."""

    centres = camera_centres(extrinsics)
    rotation = extrinsics[:, :3, :3]
    forward = rotation.transpose(1, 2)[:, :, 2]
    forward = F.normalize(forward, dim=-1)
    identity = torch.eye(3, device=extrinsics.device, dtype=extrinsics.dtype)
    projectors = identity[None] - forward[:, :, None] * forward[:, None, :]
    system = projectors.sum(dim=0)
    right = (projectors @ centres[..., None]).sum(dim=0)[:, 0]
    return torch.linalg.solve(system + 1e-5 * identity, right)


def nearest_rotation(matrix):
    u, _, vh = torch.linalg.svd(matrix)
    rotation = u @ vh
    if torch.linalg.det(rotation) < 0:
        u[:, -1] = -u[:, -1]
        rotation = u @ vh
    return rotation


def rotation_between(source, target):
    """Return the shortest rotation mapping one non-zero vector to another."""

    source = F.normalize(source, dim=0)
    target = F.normalize(target, dim=0)
    cross = torch.linalg.cross(source, target)
    sine = torch.linalg.vector_norm(cross)
    cosine = torch.dot(source, target).clamp(-1.0, 1.0)
    identity = torch.eye(3, device=source.device, dtype=source.dtype)
    if float(sine) < 1e-6:
        if float(cosine) > 0:
            return identity
        basis = source.new_tensor([1.0, 0.0, 0.0])
        if abs(float(torch.dot(source, basis))) > 0.9:
            basis = source.new_tensor([0.0, 1.0, 0.0])
        axis = F.normalize(torch.linalg.cross(source, basis), dim=0)
        return 2.0 * axis[:, None] * axis[None, :] - identity
    x, y, z = cross
    skew = torch.stack((
        torch.stack((x.new_zeros(()), -z, y)),
        torch.stack((z, x.new_zeros(()), -x)),
        torch.stack((-y, x, x.new_zeros(()))),
    ))
    return identity + skew + (skew @ skew) * ((1.0 - cosine) / sine.square())


def weighted_umeyama_similarity(source, target, weights=None):
    """Fit target = scale * source @ rotation.T + translation.

    The implementation is intentionally small and torch-only so the camera
    alignment can be unit-tested without introducing another dependency.
    """

    if source.ndim != 2 or source.shape != target.shape or source.shape[1] != 3:
        raise ValueError("source and target must have shape [N, 3]")
    if len(source) < 3:
        raise ValueError("Umeyama similarity requires at least three points")
    if weights is None:
        weights = source.new_ones(len(source))
    weights = weights.to(device=source.device, dtype=source.dtype).clamp_min(0.0)
    total = weights.sum().clamp_min(1e-8)
    source_mean = (source * weights[:, None]).sum(0) / total
    target_mean = (target * weights[:, None]).sum(0) / total
    source_zero = source - source_mean
    target_zero = target - target_mean
    covariance = (
        weights[:, None, None]
        * target_zero[:, :, None]
        * source_zero[:, None, :]
    ).sum(0) / total
    u, singular, vh = torch.linalg.svd(covariance)
    correction = torch.eye(3, device=source.device, dtype=source.dtype)
    if torch.linalg.det(u @ vh) < 0:
        correction[-1, -1] = -1.0
    rotation = u @ correction @ vh
    variance = (
        weights * source_zero.square().sum(-1)
    ).sum() / total
    scale = (singular * correction.diagonal()).sum() / variance.clamp_min(1e-8)
    translation = target_mean - scale * (source_mean @ rotation.T)
    return rotation, scale, translation


def condition_camera_similarity(
    predicted_extrinsics,
    data_condition,
    data_object_centre,
    predicted_object_centre,
):
    """Robustly map dataset cameras into the predicted VGGT world frame.

    K=1 is anchored exactly to the predicted condition camera and uses only a
    radial scale estimate.  K=2 additionally aligns the observed camera
    baseline.  K>=3 uses an iteratively reweighted Umeyama fit over condition
    camera centres.  This avoids the legacy object-centre translation anchor,
    which could move otherwise valid condition cameras away from VGGT poses.
    """

    predicted_rotation = predicted_extrinsics[:, :3, :3]
    data_rotation = data_condition[:, :3, :3]
    predicted_centres = camera_centres(predicted_extrinsics)
    data_centres = camera_centres(data_condition)
    count = len(data_centres)

    orientation_candidates = predicted_rotation.transpose(1, 2) @ data_rotation
    orientation_rotation = nearest_rotation(orientation_candidates.mean(dim=0))

    if count == 1:
        rotation = orientation_candidates[0]
        data_radius = torch.linalg.vector_norm(
            data_centres[0] - data_object_centre
        ).clamp_min(1e-4)
        predicted_radius = torch.linalg.vector_norm(
            predicted_centres[0] - predicted_object_centre
        ).clamp_min(1e-4)
        scale = predicted_radius / data_radius
        translation = predicted_centres[0] - scale * (
            data_centres[0] @ rotation.T
        )
        fit_weights = data_centres.new_ones(1)
        method = "relative_k1"
    elif count == 2:
        source_baseline = data_centres[1] - data_centres[0]
        target_baseline = predicted_centres[1] - predicted_centres[0]
        correction = rotation_between(
            orientation_rotation @ source_baseline,
            target_baseline,
        )
        rotation = correction @ orientation_rotation
        scale = torch.linalg.vector_norm(target_baseline) / torch.linalg.vector_norm(
            source_baseline
        ).clamp_min(1e-6)
        translation = predicted_centres.mean(0) - scale * (
            data_centres.mean(0) @ rotation.T
        )
        fit_weights = data_centres.new_ones(2)
        method = "relative_k2_baseline"
    else:
        fit_weights = data_centres.new_ones(count)
        rotation, scale, translation = weighted_umeyama_similarity(
            data_centres, predicted_centres, fit_weights
        )
        for _ in range(3):
            mapped = scale * (data_centres @ rotation.T) + translation
            residual = torch.linalg.vector_norm(mapped - predicted_centres, dim=-1)
            robust_delta = (1.5 * residual.median()).clamp_min(1e-4)
            fit_weights = torch.where(
                residual <= robust_delta,
                torch.ones_like(residual),
                robust_delta / residual.clamp_min(1e-8),
            )
            rotation, scale, translation = weighted_umeyama_similarity(
                data_centres, predicted_centres, fit_weights
            )
        method = "robust_umeyama"

    return rotation, scale, translation, fit_weights, method


def pose_constrained_camera_similarity(
    predicted_extrinsics,
    data_condition,
    data_object_centre,
    predicted_object_centre,
):
    """Map dataset cameras into the VGGT gauge without rotating away poses.

    The previous K=1 path first matched the condition-camera rotation and then
    applied an object-ray correction.  That second rotation made the mapped
    condition camera disagree with the VGGT-predicted camera by tens of
    degrees.  The previous K=2 path had the analogous failure mode: a baseline
    correction improved camera-centre fit by sacrificing the observed camera
    rotations.

    This fit treats the paired condition-camera rotations as the authoritative
    gauge constraint.  Scale is estimated independently from object radius for
    K=1 and from all pairwise camera baselines for K>=2.  Translation then
    minimizes the paired camera-centre residual.  Consequently a single view
    has exact pose agreement, while multiple views expose VGGT pose
    inconsistency as a residual instead of hiding it inside a wrong rotation.
    """

    predicted_rotation = predicted_extrinsics[:, :3, :3]
    data_rotation = data_condition[:, :3, :3]
    predicted_centres = camera_centres(predicted_extrinsics)
    data_centres = camera_centres(data_condition)
    count = len(data_centres)
    if count <= 0:
        raise ValueError("pose-constrained Sim(3) requires a condition camera")

    orientation_candidates = predicted_rotation.transpose(1, 2) @ data_rotation
    rotation = nearest_rotation(orientation_candidates.mean(dim=0))

    if count == 1:
        data_radius = torch.linalg.vector_norm(
            data_centres[0] - data_object_centre
        ).clamp_min(1e-4)
        predicted_radius = torch.linalg.vector_norm(
            predicted_centres[0] - predicted_object_centre
        ).clamp_min(1e-4)
        scale = predicted_radius / data_radius
        method = "pose_constrained_k1"
    else:
        source_distances = []
        target_distances = []
        for left in range(count):
            for right in range(left + 1, count):
                source_distances.append(
                    torch.linalg.vector_norm(data_centres[left] - data_centres[right])
                )
                target_distances.append(
                    torch.linalg.vector_norm(
                        predicted_centres[left] - predicted_centres[right]
                    )
                )
        source_distances = torch.stack(source_distances)
        target_distances = torch.stack(target_distances)
        valid = source_distances > 1e-5
        if valid.any():
            scale = torch.median(
                target_distances[valid] / source_distances[valid].clamp_min(1e-6)
            )
        else:
            data_radius = torch.linalg.vector_norm(
                data_centres - data_object_centre, dim=-1
            ).median().clamp_min(1e-4)
            predicted_radius = torch.linalg.vector_norm(
                predicted_centres - predicted_object_centre, dim=-1
            ).median().clamp_min(1e-4)
            scale = predicted_radius / data_radius
        method = f"pose_constrained_k{count}"

    mapped_without_translation = scale * (data_centres @ rotation.T)
    translation = (predicted_centres - mapped_without_translation).mean(dim=0)
    fit_weights = data_centres.new_ones(count)
    return rotation, scale, translation, fit_weights, method


def align_dataset_cameras(
    prediction, sample, frame, device, return_similarity=False, mode="legacy"
):
    source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    predicted_extrinsics, _, _ = prepare_cameras(
        prediction, source_hw, source_hw=source_hw
    )
    predicted_extrinsics = predicted_extrinsics.float()
    data_condition, _ = dataset_cameras(sample["condition_views"], source_hw)
    data_target, target_intrinsics = dataset_cameras(
        sample["target_views"], source_hw
    )
    data_orbit, _ = dataset_cameras(sample["orbit_views"], source_hw)
    data_condition = data_condition.to(device)
    data_target = data_target.to(device)
    data_orbit = data_orbit.to(device)
    target_intrinsics = target_intrinsics.to(device)

    rp_ = predicted_extrinsics[:, :3, :3]
    rd = data_condition[:, :3, :3]
    candidates = rp_.transpose(1, 2) @ rd
    q = nearest_rotation(candidates.mean(dim=0))
    cp = camera_centres(predicted_extrinsics)
    cd = camera_centres(data_condition)
    data_object_centre = camera_look_at_centre(data_orbit)
    fit_weights = cd.new_ones(len(cd))
    alignment_method = "legacy_object_centre"
    use_pose_condition_sim3 = mode in (
        "pose_condition_sim3",
        "hybrid_pose_condition_sim3",
    )
    use_condition_sim3 = (
        mode == "condition_sim3"
        or (mode == "hybrid_condition_sim3" and len(cd) >= 2)
    )
    use_legacy = (
        mode == "legacy"
        or (mode == "hybrid_condition_sim3" and len(cd) == 1)
    )
    if use_pose_condition_sim3:
        q, scale, translation, fit_weights, alignment_method = (
            pose_constrained_camera_similarity(
                predicted_extrinsics,
                data_condition,
                data_object_centre,
                frame.centre,
            )
        )
    elif use_condition_sim3:
        q, scale, translation, fit_weights, alignment_method = (
            condition_camera_similarity(
                predicted_extrinsics,
                data_condition,
                data_object_centre,
                frame.centre,
            )
        )
    elif use_legacy:
        if len(cd) == 1:
            data_ray = cd[0] - data_object_centre
            predicted_ray = cp[0] - frame.centre
            # Camera orientation fixes the twist; this correction aligns the
            # camera-to-object direction, resolving the remaining K=1 ambiguity.
            q = rotation_between(q @ data_ray, predicted_ray) @ q
        if len(cd) >= 2:
            data_distances, pred_distances = [], []
            for left in range(len(cd)):
                for right in range(left + 1, len(cd)):
                    data_distances.append(torch.linalg.vector_norm(cd[left] - cd[right]))
                    pred_distances.append(torch.linalg.vector_norm(cp[left] - cp[right]))
            data_distance = torch.stack(data_distances)
            pred_distance = torch.stack(pred_distances)
            valid = data_distance > 1e-5
            scale = torch.median(
                pred_distance[valid] / data_distance[valid].clamp_min(1e-6)
            )
        else:
            data_radius = torch.linalg.vector_norm(
                cd[0] - data_object_centre
            ).clamp_min(1e-4)
            pred_radius = torch.linalg.vector_norm(
                cp[0] - frame.centre
            ).clamp_min(1e-4)
            scale = pred_radius / data_radius
        # Anchor the dataset optical-axis intersection to the predicted object
        # centre. This is retained only for reproducibility of frozen results.
        translation = frame.centre - scale * (data_object_centre @ q.T)
    else:
        raise ValueError(f"unknown camera alignment mode: {mode}")

    def transform(extrinsics):
        centres = camera_centres(extrinsics)
        mapped_centres = scale * (centres @ q.T) + translation
        rotations = extrinsics[:, :3, :3] @ q.T
        mapped_translation = -(rotations @ mapped_centres[..., None]).squeeze(-1)
        return torch.cat((rotations, mapped_translation[..., None]), dim=-1)

    mapped_condition = transform(data_condition)
    mapped_target = transform(data_target)
    centre_errors = torch.linalg.vector_norm(
        camera_centres(mapped_condition) - cp, dim=-1
    )
    centre_error = centre_errors.mean()
    mapped_object_centre = scale * (data_object_centre @ q.T) + translation
    object_centre_error = torch.linalg.vector_norm(mapped_object_centre - frame.centre)
    rotation_errors = torch.rad2deg(torch.acos(
        (((mapped_condition[:, :3, :3] @ rp_.transpose(1, 2))
          .diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1.0, 1.0)
    ))
    rotation_error = rotation_errors.mean()
    metrics = {
        "similarity_scale": float(scale),
        "condition_centre_alignment_error": float(centre_error),
        "condition_centre_alignment_p95_error": float(
            torch.quantile(centre_errors, 0.95)
        ),
        "condition_rotation_alignment_deg": float(rotation_error),
        "condition_rotation_alignment_p95_deg": float(
            torch.quantile(rotation_errors, 0.95)
        ),
        "condition_rotation_alignment_max_deg": float(rotation_errors.max()),
        "object_centre_alignment_error": float(object_centre_error),
        "condition_camera_count": int(len(cd)),
        "camera_alignment_mode": str(mode),
        "camera_alignment_method": alignment_method,
        "camera_alignment_weight_min": float(fit_weights.min()),
    }
    if return_similarity:
        return mapped_target, target_intrinsics, metrics, {
            "scale": scale,
            "rotation": q,
            "translation": translation,
        }
    return mapped_target, target_intrinsics, metrics


def scale_intrinsics(
    intrinsics,
    size: int | tuple[int, int],
    source_hw: tuple[int, int] = (518, 518),
):
    output_height, output_width = (
        (int(size), int(size)) if isinstance(size, int)
        else (int(size[0]), int(size[1]))
    )
    source_height, source_width = int(source_hw[0]), int(source_hw[1])
    transform = intrinsics.new_tensor(
        [
            [output_width / source_width, 0, 0],
            [0, output_height / source_height, 0],
            [0, 0, 1],
        ]
    )
    return transform[None] @ intrinsics


def render_external(prediction, sample, completion, extrinsics, intrinsics, size):
    base = scene_gaussians(prediction, sample["valid"])
    gaussians = base if completion is None else append_completion(base, completion)
    intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    rows, values = [], []
    for slot in range(len(extrinsics)):
        target = F.interpolate(
            sample["target_gt"][slot : slot + 1].float().to(base["xyz"].device),
            (size, size), mode="bilinear", align_corners=False, antialias=True,
        )[0]
        mask = F.interpolate(
            sample["target_mask"][slot : slot + 1, None].float().to(base["xyz"].device),
            (size, size), mode="nearest",
        )[0, 0]
        valid = F.interpolate(
            sample["target_valid"][slot : slot + 1, None].float().to(base["xyz"].device),
            (size, size), mode="nearest",
        )[0, 0]
        rgb, alpha = rasterize(
            gaussians, extrinsics[slot], intrinsics[slot], bottom, size
        )
        metrics = view_metrics(rgb, alpha, target, mask, valid)
        rows.append({
            key: value for key, value in metrics.items()
            if key not in ("loss", "object_loss")
        })
        values.append((metrics["loss"], metrics["object_loss"], rgb, alpha, mask))
    return rows, values


def render_condition_rgb(prediction, sample, completion, size, max_views=None):
    base = scene_gaussians(prediction, sample["valid"])
    gaussians = base if completion is None else append_completion(base, completion)
    extrinsics, intrinsics, bottom = prepare_cameras(prediction, size)
    count = len(extrinsics) if max_views is None else min(len(extrinsics), max_views)
    return [
        rasterize(gaussians, extrinsics[index], intrinsics[index], bottom, size)[0]
        for index in range(count)
    ]


def render_condition_metrics(prediction, sample, completion, size):
    base = scene_gaussians(prediction, sample["valid"])
    gaussians = base if completion is None else append_completion(base, completion)
    extrinsics, intrinsics, bottom = prepare_cameras(prediction, size)
    rows = []
    for slot in range(len(extrinsics)):
        target = F.interpolate(
            sample["condition_gt"][slot : slot + 1].float().to(base["xyz"].device),
            (size, size), mode="bilinear", align_corners=False, antialias=True,
        )[0]
        mask = F.interpolate(
            sample["condition_mask"][slot : slot + 1, None].float().to(base["xyz"].device),
            (size, size), mode="nearest",
        )[0, 0]
        valid = F.interpolate(
            sample["valid"][slot : slot + 1, None].float().to(base["xyz"].device),
            (size, size), mode="nearest",
        )[0, 0]
        rgb, alpha = rasterize(
            gaussians, extrinsics[slot], intrinsics[slot], bottom, size
        )
        metrics = view_metrics(rgb, alpha, target, mask, valid)
        rows.append({
            key: value for key, value in metrics.items()
            if key not in ("loss", "object_loss")
        })
    return rows


def completion_external_regularizers(completion, sample, extrinsics, intrinsics, size):
    intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    coverages, leakages = [], []
    for slot in range(len(extrinsics)):
        mask = F.interpolate(
            sample["target_mask"][slot : slot + 1, None].float().to(extrinsics.device),
            (size, size), mode="nearest",
        )[0, 0]
        _, alpha = rasterize(
            completion, extrinsics[slot], intrinsics[slot], bottom, size
        )
        coverage = (alpha * mask).sum() / mask.sum().clamp_min(1.0)
        dilated = F.max_pool2d(mask[None, None], 9, stride=1, padding=4)[0, 0]
        outside = 1.0 - dilated
        leakage = (alpha * outside).sum() / outside.sum().clamp_min(1.0)
        coverages.append(coverage)
        leakages.append(leakage)
    return torch.stack(coverages), torch.stack(leakages)


def load_model_and_head(args, config, device):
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
    head = ObjectCompletionHead(
        token_dim=2048,
        query_dim=int(config["query_dim"]),
        query_count=int(config["query_count"]),
    ).to(device)
    if args.initial_head.exists():
        initial = torch.load(args.initial_head, map_location="cpu")
        head.load_state_dict(initial["head"])
    return model, head


def decode_completion(head, prediction, tokens, sample, config):
    k = sample["condition_count"]
    foreground = predicted_foreground_probability(prediction, sample["valid"], k)
    frame = estimate_anisotropic_frame(
        prediction, foreground, sample["valid"], k
    )
    if config.get("support_mode", "anisotropic") == "isotropic":
        frame = ObjectFrame(
            centre=frame.centre,
            radius=frame.radius,
            base_scale=frame.base_scale,
        )
    raw = head(tokens[:, :k], frame)
    completion, missing_gate = gate_projected_visibility(
        raw, prediction, sample, frame, k,
        silhouette_margin_px=int(config["silhouette_margin_px"]),
        scale_cap_ratio=float(config["local_scale_cap_ratio"]),
        foreground_probability=foreground,
    )
    return completion, missing_gate, foreground, frame


def target_depth_teacher(model, target_images, device, dtype):
    """Infer frozen VGGT pseudo-depth for held-out real target RGBs."""

    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        teacher_prediction = model(target_images[None].to(device))
    depth = teacher_prediction["depth"].float()
    while depth.ndim > 4 and depth.shape[-1] == 1:
        depth = depth.squeeze(-1)
    if depth.ndim == 4 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 3:
        raise ValueError(f"unexpected teacher depth shape: {tuple(depth.shape)}")
    depth = depth.detach()
    del teacher_prediction
    return depth


def rendered_depth_distillation_loss(
    prediction, sample, completion, extrinsics, intrinsics, teacher_depth, size,
):
    """Scale-invariant target-depth loss through differentiable Gaussian rendering."""

    from gsplat import rasterization

    base = scene_gaussians(prediction, sample["valid"])
    gaussians = append_completion(base, completion)
    intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    losses = []
    for slot in range(len(extrinsics)):
        viewmat = torch.cat((extrinsics[slot], bottom), dim=0).unsqueeze(0)
        rendered, alpha, _ = rasterization(
            means=gaussians["xyz"],
            quats=gaussians["rotation"],
            scales=gaussians["scale"],
            opacities=gaussians["opacity"].squeeze(-1),
            colors=gaussians["color"],
            viewmats=viewmat,
            Ks=intrinsics[slot : slot + 1],
            width=size,
            height=size,
            sh_degree=None,
            near_plane=0.01,
            far_plane=1e10,
            render_mode="ED",
        )
        candidate = rendered[0, :, :, 0].clamp_min(1e-5)
        opacity = alpha[0, :, :, 0]
        teacher = F.interpolate(
            teacher_depth[slot : slot + 1, None],
            (size, size), mode="bilinear", align_corners=False,
        )[0, 0].clamp_min(1e-5)
        mask = F.interpolate(
            sample["target_mask"][slot : slot + 1, None].float().to(candidate.device),
            (size, size), mode="nearest",
        )[0, 0] > 0.5
        valid = mask & (opacity > 0.10) & torch.isfinite(candidate) & torch.isfinite(teacher)
        if int(valid.sum()) < 100:
            continue
        scale = (
            torch.median(candidate.detach()[valid])
            / torch.median(teacher[valid]).clamp_min(1e-6)
        )
        target = (teacher * scale).clamp_min(1e-5)
        losses.append(
            (torch.log(candidate[valid]) - torch.log(target[valid])).abs().mean()
        )
    if not losses:
        return completion["xyz"].sum() * 0.0
    return torch.stack(losses).mean()


def paired_evaluate(
    model, head, records, protocol, config, output, device, dtype,
    filename="paired_validation.json",
):
    rows = defaultdict(list)
    diagnostics = []
    condition_counts = [int(value) for value in config["condition_counts"]]
    head.eval()
    for scene_index, record in enumerate(records):
        for k in condition_counts:
            sample = load_real_sample(
                record, protocol, 200000 + scene_index, k, config, "distributed"
            )
            prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
            with torch.inference_mode():
                completion, gate, foreground, frame = decode_completion(
                    head, prediction, tokens, sample, config
                )
                target_extrinsics, target_intrinsics, alignment = align_dataset_cameras(
                    prediction, sample, frame, device
                )
                for variant, payload in (("baseline", None), ("candidate", completion)):
                    rendered, _ = render_external(
                        prediction, sample, payload, target_extrinsics,
                        target_intrinsics, int(config["render_size"]),
                    )
                    for row in rendered:
                        rows[(variant, "target", k)].append({
                            **row, "scene": record["scene"], "condition_count": k,
                        })
                    condition_rendered = render_condition_metrics(
                        prediction, sample, payload, int(config["render_size"])
                    )
                    for row in condition_rendered:
                        rows[(variant, "condition", k)].append({
                            **row, "scene": record["scene"], "condition_count": k,
                        })
                diagnostics.append({
                    "scene": record["scene"], "condition_count": k,
                    "foreground_mean": float(foreground.mean()),
                    "missing_gate_mean": float(gate.mean()),
                    "frame_radius": float(frame.radius),
                    "frame_extents": (
                        [float(value) for value in frame.extents]
                        if frame.extents is not None
                        else [float(frame.radius)] * 3
                    ),
                    **alignment,
                })
            print(f"EVAL {scene_index + 1}/{len(records)} {record['scene']} K={k}", flush=True)
            del prediction, completion, sample
            torch.cuda.empty_cache()
    metrics = {}
    deltas = {}
    condition_deltas = {}
    for k in condition_counts:
        metrics[f"baseline_k{k}"] = aggregate(rows[("baseline", "target", k)])
        metrics[f"candidate_k{k}"] = aggregate(rows[("candidate", "target", k)])
        metrics[f"baseline_condition_k{k}"] = aggregate(
            rows[("baseline", "condition", k)]
        )
        metrics[f"candidate_condition_k{k}"] = aggregate(
            rows[("candidate", "condition", k)]
        )
        deltas[f"k{k}"] = {
            key: metrics[f"candidate_k{k}"][key] - metrics[f"baseline_k{k}"][key]
            for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1")
        }
        condition_deltas[f"k{k}"] = {
            key: metrics[f"candidate_condition_k{k}"][key]
            - metrics[f"baseline_condition_k{k}"][key]
            for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1")
        }
    candidate_psnr = [metrics[f"candidate_k{k}"]["psnr"] for k in condition_counts]
    monotonic_steps = [
        candidate_psnr[index + 1] - candidate_psnr[index]
        for index in range(len(candidate_psnr) - 1)
    ]
    result = {
        "metrics": metrics,
        "deltas": deltas,
        "condition_deltas": condition_deltas,
        "candidate_psnr_monotonic_steps": monotonic_steps,
        "candidate_psnr_nondecreasing": all(value >= -0.01 for value in monotonic_steps),
        "diagnostics": diagnostics,
        "rows": {
            f"{variant}_{split}_k{k}": value
            for (variant, split, k), value in rows.items()
        },
        "real_input_only": True,
        "mvgen_instantiated": False,
        "oracle_mask_used_for_frame_or_gate": False,
        "target_mask_used_for_supervision_and_metrics_only": True,
        "condition_mask_used_for_metrics_only": True,
        "test_split_accessed": False,
    }
    (output / filename).write_text(json.dumps(result, indent=2) + "\n")
    return result


def regression_violations(result, config):
    target_psnr = [value["psnr"] for value in result["deltas"].values()]
    target_object_psnr = [
        value["object_psnr"] for value in result["deltas"].values()
    ]
    condition_psnr = [
        value["psnr"] for value in result["condition_deltas"].values()
    ]
    violations = []
    target_threshold = float(config.get("stop_target_mean_psnr_below", -0.01))
    object_threshold = float(
        config.get("stop_target_mean_object_psnr_below", -0.05)
    )
    condition_threshold = float(config.get("stop_condition_psnr_below", -0.05))
    monotonic_threshold = float(config.get("stop_monotonic_step_below", -0.05))
    if sum(target_psnr) / len(target_psnr) < target_threshold:
        violations.append("mean target PSNR gain regressed")
    if sum(target_object_psnr) / len(target_object_psnr) < object_threshold:
        violations.append("mean target-object PSNR gain regressed")
    if min(condition_psnr) < condition_threshold:
        violations.append("condition-view PSNR regressed")
    if min(result["candidate_psnr_monotonic_steps"]) < monotonic_threshold:
        violations.append("K monotonicity regressed")
    return violations


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.steps is not None:
        config["steps"] = args.steps
    if args.train_scenes is not None:
        config["train_scenes"] = args.train_scenes
    if args.validation_scenes is not None:
        config["validation_scenes"] = args.validation_scenes
    if args.smoke_only:
        config.update({"steps": 1, "train_scenes": 1, "validation_scenes": 1})
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "resolved_config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")
    train_records = balanced_validation_records(
        list(protocol["train_scenes"]), int(config["train_scenes"])
    )
    validation_records = balanced_validation_records(
        list(protocol["validation_scenes"]), int(config["validation_scenes"])
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model, head = load_model_and_head(args, config, device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=float(config["learning_rate"]), weight_decay=0.01
    )
    counts = [int(value) for value in config["condition_counts"]]
    trace = []
    start_step = 0
    stopped_early = None
    if args.resume is not None:
        resumed = torch.load(args.resume, map_location="cpu")
        head.load_state_dict(resumed["head"])
        optimizer.load_state_dict(resumed["optimizer"])
        start_step = int(resumed["step"])
        trace = list(resumed.get("trace", []))
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(start_step, int(config["steps"])):
        record = train_records[step % len(train_records)]
        k = counts[step % len(counts)]
        policy = "distributed" if (step // len(counts)) % 2 == 0 else "clustered"
        sample = load_real_sample(record, protocol, step, k, config, policy)
        prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
        completion, missing_gate, foreground, frame = decode_completion(
            head, prediction, tokens, sample, config
        )
        target_extrinsics, target_intrinsics, alignment = align_dataset_cameras(
            prediction, sample, frame, device
        )
        _, target_values = render_external(
            prediction, sample, completion, target_extrinsics, target_intrinsics,
            int(config["render_size"]),
        )
        with torch.no_grad():
            base_condition = render_condition_rgb(
                prediction, sample, None, int(config["render_size"]), max_views=2
            )
        candidate_condition = render_condition_rgb(
            prediction, sample, completion, int(config["render_size"]), max_views=2
        )
        target_loss = torch.stack([value[0] for value in target_values]).mean()
        object_loss = torch.stack([value[1] for value in target_values]).mean()
        coverage, leakage = completion_external_regularizers(
            completion, sample, target_extrinsics, target_intrinsics,
            int(config["render_size"]),
        )
        coverage_loss = F.relu(0.06 - coverage).mean()
        leakage_loss = F.relu(leakage - 0.01).mean()
        condition_distill = torch.stack([
            F.l1_loss(candidate, baseline)
            for candidate, baseline in zip(candidate_condition, base_condition)
        ]).mean()
        geometry_depth_loss = completion["xyz"].sum() * 0.0
        geometry_depth_weight = float(config.get("geometry_depth_weight", 0.0))
        if geometry_depth_weight > 0:
            teacher_depth = target_depth_teacher(
                model, sample["target_gt"], device, dtype
            )
            geometry_depth_loss = rendered_depth_distillation_loss(
                prediction, sample, completion, target_extrinsics,
                target_intrinsics, teacher_depth, int(config["render_size"]),
            )
            del teacher_depth
        loss = (
            target_loss + 0.25 * object_loss
            + float(config["condition_distill_weight"]) * condition_distill
            + 0.20 * coverage_loss + 0.10 * leakage_loss
            + 0.0002 * completion["opacity"].mean()
            + geometry_depth_weight * geometry_depth_loss
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}: {float(loss)}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0))
        optimizer.step()
        row = {
            "step": step + 1, "scene": record["scene"], "condition_count": k,
            "condition_policy": policy, "loss": float(loss),
            "target_loss": float(target_loss), "object_loss": float(object_loss),
            "condition_distill": float(condition_distill),
            "geometry_depth_loss": float(geometry_depth_loss),
            "completion_coverage": float(coverage.mean()),
            "completion_leakage": float(leakage.mean()),
            "foreground_mean": float(foreground.mean()),
            "missing_gate_mean": float(missing_gate.mean()),
            "frame_radius": float(frame.radius),
            "frame_extents": (
                [float(value) for value in frame.extents]
                if frame.extents is not None
                else [float(frame.radius)] * 3
            ),
            "grad_norm": grad_norm, **alignment,
            "elapsed_seconds": time.perf_counter() - started,
        }
        trace.append(row)
        print(json.dumps(row), flush=True)
        checkpoint_every = int(config.get("checkpoint_every", 0))
        if checkpoint_every and (step + 1) % checkpoint_every == 0:
            torch.save({
                "stage": "P1_anisotropic_real_k_in_progress",
                "step": step + 1,
                "head": head.state_dict(),
                "optimizer": optimizer.state_dict(),
                "trace": trace,
                "config": config,
                "test_split_accessed": False,
            }, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(
                json.dumps(trace, indent=2) + "\n"
            )
        del prediction, completion, sample, loss
        torch.cuda.empty_cache()

        validation_every = int(config.get("periodic_validation_every", 0))
        if validation_every and (step + 1) % validation_every == 0:
            audit_scene_count = min(
                int(config.get("periodic_validation_scenes", 8)),
                len(validation_records),
            )
            audit = paired_evaluate(
                model, head, validation_records[:audit_scene_count], protocol,
                config, args.output, device, dtype,
                filename=f"periodic_validation_step_{step + 1}.json",
            )
            violations = regression_violations(audit, config)
            audit_status = {
                "step": step + 1,
                "violations": violations,
                "stopped": bool(violations),
                "test_split_accessed": False,
            }
            (args.output / f"periodic_status_step_{step + 1}.json").write_text(
                json.dumps(audit_status, indent=2) + "\n"
            )
            head.train()
            if violations:
                stopped_early = audit_status
                break

    if stopped_early is not None:
        torch.save({
            "stage": "P3_anisotropic_real_k_stopped_for_regression",
            "head": head.state_dict(), "config": config,
            "stop": stopped_early, "test_split_accessed": False,
        }, args.output / "stopped_completion_head.pt")
        (args.output / "train_trace.json").write_text(
            json.dumps(trace, indent=2) + "\n"
        )
        summary = {
            "status": "stopped_for_regression",
            "train_steps": len(trace),
            "train_scenes": len(train_records),
            "stop": stopped_early,
            "real_input_only": True,
            "mvgen_instantiated": False,
            "oracle_mask_used_for_frame_or_gate": False,
            "test_split_accessed": False,
        }
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print("SUMMARY " + json.dumps(summary), flush=True)
        return

    torch.save({
        "stage": "P1_anisotropic_real_k",
        "head": head.state_dict(), "config": config,
        "real_input_only": True, "mvgen_instantiated": False,
        "oracle_mask_used_for_frame_or_gate": False,
        "target_mask_used_for_supervision_and_metrics_only": True,
        "test_split_accessed": False,
    }, args.output / "completion_head.pt")
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    validation = paired_evaluate(
        model, head, validation_records, protocol, config, args.output, device, dtype
    )
    summary = {
        "train_steps": len(trace), "train_scenes": len(train_records),
        "validation_scenes": len(validation_records),
        "trainable_parameters": sum(parameter.numel() for parameter in head.parameters()),
        "peak_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "elapsed_seconds": time.perf_counter() - started,
        "validation_metrics": validation["metrics"],
        "validation_deltas": validation["deltas"],
        "validation_condition_deltas": validation["condition_deltas"],
        "candidate_psnr_monotonic_steps": validation["candidate_psnr_monotonic_steps"],
        "candidate_psnr_nondecreasing": validation["candidate_psnr_nondecreasing"],
        "real_input_only": True, "mvgen_instantiated": False,
        "oracle_mask_used_for_frame_or_gate": False,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
