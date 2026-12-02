#!/usr/bin/env python3
"""Train the Teacher-oracle visibility completion mechanism.

This stage deliberately excludes VGGT.  Partial Teacher splats selected by real
uCO3D cameras condition a hierarchical decoder that must reproduce the full
foreground object and, optionally, the full-scene Teacher background.  The
sealed blind split is never loaded.
"""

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

from teacher_3d_complement import deterministic_spatial_sample
from train_teacher_hierarchical_surface_autoencoder import projected_center_visibility
from uco3d import UCO3DDataset
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
from uco3d_real_k_adapter import load_uco3d_protocol
from visibility_conditioned_teacher_transformer import (
    VisibilityConditionedTeacherTransformer,
)


SH0 = 0.28209479177387814


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


class FullSceneTeacherDataset:
    def __init__(self, root: Path, records: list[dict], subset_lists_file: Path):
        self.records = {record["sequence_name"]: record for record in records}
        self.reported_filtered_sequences = set()
        self.splat_cache = {}
        self.camera_cache = {}
        builder = UCO3DFrameDataBuilder(
            dataset_root=str(root),
            load_images=False,
            load_depths=False,
            load_depth_masks=False,
            load_masks=False,
            load_gaussian_splats=True,
            gaussian_splats_truncate_background=False,
            gaussian_splats_load_higher_order_harms=False,
            load_sparse_point_clouds=False,
            load_point_clouds=False,
            load_segmented_point_clouds=False,
            box_crop=False,
            apply_alignment=True,
            gaussian_splat_cache_size=4,
        )
        self.dataset = UCO3DDataset(
            frame_data_builder=builder,
            sqlite_metadata_file=str(root / "metadata.sqlite"),
            # The experiment protocol is frozen from complete metadata.  The
            # official accelerated `train` set-list is not equivalent: it can
            # omit every selected frame of an otherwise valid protocol scene.
            # Use the exact, non-blind protocol frame list generated in main.
            subset_lists_file=str(subset_lists_file),
            subsets=("frozen_protocol",),
            pick_sequences=tuple(self.records),
        )
        expected = {
            (record["sequence_name"], int(frame))
            for record in records
            for frame in record["geometry_audit"]["selected_frame_numbers"]
        }
        indexed = set(self.dataset._index.index.tolist())
        missing = expected - indexed
        extra = indexed - expected
        if missing or extra:
            raise RuntimeError(
                "frozen protocol index mismatch: "
                f"missing={sorted(missing)[:8]} extra={sorted(extra)[:8]}"
            )
        # Metadata-only lookup catches stale sequence/frame references without
        # decoding images or touching the sealed split.
        for key in sorted(expected):
            _ = self.dataset.meta[key]
        print(
            f"[data-audit] scenes={len(records)} exact_frames={len(expected)} "
            "missing=0 extra=0 metadata_load=passed",
            flush=True,
        )

    def load(self, record: dict, requested_frames: list[int], desired_count: int):
        sequence = record["sequence_name"]
        # Only touch the K cameras needed by this condition.  All requested
        # frames have already passed the exact frozen-index audit above.
        frames = list(dict.fromkeys(requested_frames))
        cameras = []
        filtered = []
        for frame in frames:
            if len(cameras) >= int(desired_count):
                break
            key = (sequence, frame)
            if key in self.camera_cache:
                cameras.append(self.camera_cache[key])
                continue
            try:
                item = self.dataset[sequence, frame]
            except IndexError as error:
                raise RuntimeError(
                    f"audited frozen frame disappeared: {sequence}/{frame}"
                ) from error
            self.camera_cache[key] = item.camera
            cameras.append(item.camera)
            if sequence not in self.splat_cache:
                self.splat_cache[sequence] = item.sequence_gaussian_splats
        if filtered and record["sequence_name"] not in self.reported_filtered_sequences:
            print(
                f"[data-warning] scene={record['sequence_name']} "
                f"filtered_frames={filtered} available={len(cameras)}/{desired_count}",
                flush=True,
            )
            self.reported_filtered_sequences.add(record["sequence_name"])
        if not cameras or sequence not in self.splat_cache:
            return None, []
        return self.splat_cache[sequence], cameras


def write_frozen_subset_list(path: Path, records: list[dict]) -> int:
    """Write the exact train/internal-validation frame index, never blind data."""

    rows = []
    seen = set()
    for record in records:
        sequence = record["sequence_name"]
        for value in record["geometry_audit"]["selected_frame_numbers"]:
            key = (sequence, int(value))
            if key in seen:
                continue
            seen.add(key)
            # _image_path is required by the set-list JSON schema but frame
            # loading obtains the authoritative path from metadata.sqlite.
            rows.append([sequence, int(value), "protocol://metadata"])
    path.write_text(
        json.dumps({"frozen_protocol": rows}, indent=2) + "\n",
        encoding="utf-8",
    )
    return len(rows)


def select_camera_indices(count: int, k: int, policy: str, seed: int) -> list[int]:
    generator = random.Random(seed)
    if k >= count:
        return list(range(count))
    if policy == "clustered":
        start = generator.randrange(count)
        width = max(k, int(round(0.18 * count)))
        positions = torch.linspace(0, width - 1, k).round().long().tolist()
        return sorted({(start + int(value)) % count for value in positions})
    offset = generator.randrange(count)
    positions = torch.linspace(0, count, k + 1)[:-1].round().long().tolist()
    return sorted({(offset + int(value)) % count for value in positions})


def repeat_or_sample(splats, indices: torch.Tensor, count: int) -> torch.Tensor:
    selected = deterministic_spatial_sample(splats.means, indices, count)
    if selected.numel() == 0:
        return selected
    if selected.numel() < count:
        repeats = (count + selected.numel() - 1) // selected.numel()
        selected = selected.repeat(repeats)[:count]
    return selected


def point_features(splats, indices, center, radius, background_extent):
    xyz = (splats.means[indices].float() - center) / radius
    foreground = splats.fg_mask[indices].bool()
    extent = torch.where(
        foreground[:, None],
        xyz.new_full((len(indices), 1), 1.75),
        xyz.new_full((len(indices), 1), float(background_extent)),
    )
    xyz = torch.maximum(torch.minimum(xyz, extent), -extent)
    log_scale = (splats.scales[indices].float() - torch.log(radius)).clamp(-10.0, 2.0)
    opacity = torch.sigmoid(splats.opacities[indices].float()).reshape(-1, 1)
    rgb = (0.5 + SH0 * splats.sh0[indices].float()).clamp(0.0, 1.0)
    quaternion = F.normalize(splats.quats[indices].float(), dim=-1, eps=1e-8)
    branch = torch.stack((foreground.float(), (~foreground).float()), dim=1)
    return torch.cat((xyz, log_scale, opacity, rgb, quaternion, branch), dim=1)


def spatial_complexity(xyz: torch.Tensor, maximum: int, extent: float, resolution: int) -> int:
    if xyz.numel() == 0:
        return 0
    coordinate = torch.floor(
        (xyz.clamp(-extent, extent) + extent) / (2.0 * extent) * resolution
    ).long().clamp(0, resolution - 1)
    code = coordinate[:, 0] * resolution * resolution + coordinate[:, 1] * resolution + coordinate[:, 2]
    return int(min(maximum, max(32, torch.unique(code).numel())))


@torch.no_grad()
def prepare_case(dataset, record, k, policy, config, device):
    frozen_frames = [
        int(value)
        for value in record["geometry_audit"]["selected_frame_numbers"]
    ]
    scene_seed = sum(
        (index + 1) * ord(character)
        for index, character in enumerate(record["sequence_name"])
    )
    indices = select_camera_indices(
        len(frozen_frames), int(k), policy,
        int(config["seed"]) + scene_seed % 100000,
    )
    requested_frames = [frozen_frames[index] for index in indices]
    splats, selected_cameras = dataset.load(
        record, requested_frames, desired_count=min(int(k), len(frozen_frames))
    )
    if splats is None or not selected_cameras:
        return None
    effective_k = len(selected_cameras)
    visibility = projected_center_visibility(
        splats,
        selected_cameras,
        int(config.get("visibility_render_size", 112)),
        device,
        cell_size=int(config.get("visibility_cell_size", 4)),
    ).any(dim=0).cpu()
    opacity = torch.sigmoid(splats.opacities.flatten())
    active = torch.isfinite(splats.means).all(dim=1) & (opacity > 0.02)
    foreground = splats.fg_mask.bool()
    visible_foreground = active & foreground & visibility
    visible_background = active & ~foreground & visibility
    full_foreground = active & foreground
    full_background = active & ~foreground
    if visible_foreground.sum() < 64 or full_foreground.sum() < 128:
        return None

    # Inference can only estimate its gauge from visible points.  Using the
    # complete Teacher here would leak the hidden object's true centre/scale.
    frame_indices = torch.nonzero(visible_foreground, as_tuple=False)[:, 0]
    frame_indices = deterministic_spatial_sample(splats.means, frame_indices, 8192)
    frame_xyz = splats.means[frame_indices].float()
    center = frame_xyz.median(dim=0).values
    radius = torch.quantile(torch.linalg.vector_norm(frame_xyz - center, dim=1), 0.95).clamp_min(1e-4)

    counts = {
        "source_object": int(config["input_object_points"]),
        "source_background": int(config["input_background_points"]),
        "target_object": int(config["target_object_points"]),
        "target_background": int(config["target_background_points"]),
    }
    source_object = repeat_or_sample(splats, torch.nonzero(visible_foreground)[:, 0], counts["source_object"])
    source_background = repeat_or_sample(splats, torch.nonzero(visible_background)[:, 0], counts["source_background"])
    target_object_index = repeat_or_sample(splats, torch.nonzero(full_foreground)[:, 0], counts["target_object"])
    target_background_index = repeat_or_sample(splats, torch.nonzero(full_background)[:, 0], counts["target_background"])
    if source_background.numel() == 0:
        source_background = source_object[: counts["source_background"]]
    if target_background_index.numel() == 0:
        target_background_index = target_object_index[: counts["target_background"]]

    source_index = torch.cat((source_object, source_background))
    target_index = torch.cat((target_object_index, target_background_index))
    background_extent = float(config.get("background_extent", 8.0))
    source = point_features(splats, source_index, center, radius, background_extent)
    target = point_features(splats, target_index, center, radius, background_extent)
    missing = ~visibility[target_index]
    target_branch = torch.cat(
        (torch.zeros(len(target_object_index), dtype=torch.long), torch.ones(len(target_background_index), dtype=torch.long))
    )
    normalized_full = (splats.means.float() - center) / radius
    object_count = spatial_complexity(
        normalized_full[full_foreground],
        int(config["object_roots"]) * int(config["children_per_root"]),
        1.75,
        int(config.get("count_voxel_resolution", 48)),
    )
    background_count = spatial_complexity(
        normalized_full[full_background],
        int(config["background_roots"]) * int(config["children_per_root"]),
        background_extent,
        int(config.get("count_voxel_resolution", 48)),
    )
    missing_object_count = spatial_complexity(
        normalized_full[full_foreground & ~visibility],
        int(config["object_roots"]) * int(config["children_per_root"]),
        1.75,
        int(config.get("count_voxel_resolution", 48)),
    )
    missing_background_count = spatial_complexity(
        normalized_full[full_background & ~visibility],
        int(config["background_roots"]) * int(config["children_per_root"]),
        background_extent,
        int(config.get("count_voxel_resolution", 48)),
    )
    context = torch.tensor(
        [
            float(effective_k) / 8.0,
            float(visible_foreground.sum()) / max(1.0, float(full_foreground.sum())),
            float(visible_background.sum()) / max(1.0, float(full_background.sum())),
            1.0 if policy == "distributed" else 0.0,
        ],
        dtype=torch.float32,
    )
    return {
        "source": source,
        "target": target,
        "target_branch": target_branch,
        "target_missing": missing,
        "target_count": torch.tensor([object_count, background_count], dtype=torch.long),
        "target_missing_count": torch.tensor(
            [missing_object_count, missing_background_count], dtype=torch.long
        ),
        "context": context,
        "scene": record["sequence_name"],
        "k": int(effective_k),
        "policy": policy,
        "foreground_missing_fraction": float((full_foreground & ~visibility).sum()) / max(1.0, float(full_foreground.sum())),
        "background_missing_fraction": float((full_background & ~visibility).sum()) / max(1.0, float(full_background.sum())),
    }


def stable_distance(left, right):
    squared = (
        left.square().sum(-1, keepdim=True)
        + right.square().sum(-1)[None]
        - 2.0 * left @ right.T
    ).clamp_min(0.0)
    return torch.sqrt(squared + 1e-8)


def branch_loss(
    prediction, target, target_branch, target_missing, target_count,
    branch, config, batch_index=0, completion_only=False,
    target_missing_count=None,
):
    pred_mask = prediction["branch_id"][batch_index] == branch
    truth_mask = target_branch == branch
    all_pred_xyz = prediction["xyz"][batch_index, pred_mask].float()
    all_probability = torch.sigmoid(
        prediction["presence_logit"][batch_index, pred_mask].float()
    )
    truth = target[truth_mask].float()
    missing = target_missing[truth_mask]
    if completion_only:
        truth = truth[missing]
        missing = torch.ones(len(truth), dtype=torch.bool, device=truth.device)
    if len(truth) == 0:
        desired = all_probability.new_zeros(())
        count = F.smooth_l1_loss(
            prediction["predicted_log_count"][batch_index, branch].float(),
            torch.log1p(desired),
        )
        presence_count = all_probability.mean()
        presence_geometry = F.binary_cross_entropy_with_logits(
            prediction["presence_logit"][batch_index, pred_mask].float(),
            torch.zeros_like(all_probability),
        )
        loss = (
            float(config["count_weight"]) * count
            + float(config["presence_count_weight"]) * presence_count
            + float(config.get("presence_geometry_weight", 0.0)) * presence_geometry
        )
        return loss, {
            "chamfer": 0.0,
            "coverage_p95": 0.0,
            "missing_coverage_p95": 0.0,
            "predicted_presence": float(all_probability.sum().detach()),
            "target_count": 0.0,
            "opacity_l1": 0.0,
            "color_l1": 0.0,
        }
    maximum_pred = int(config.get("match_pred_points", len(all_pred_xyz)))
    maximum_truth = int(config.get("match_target_points", len(truth)))
    pred_pick = torch.linspace(
        0, len(all_pred_xyz) - 1, min(maximum_pred, len(all_pred_xyz)),
        device=all_pred_xyz.device,
    ).round().long()
    truth_pick = torch.linspace(
        0, len(truth) - 1, min(maximum_truth, len(truth)),
        device=truth.device,
    ).round().long()
    pred_xyz = all_pred_xyz[pred_pick]
    probability = all_probability[pred_pick]
    truth = truth[truth_pick]
    missing = missing[truth_pick]
    truth_xyz = truth[:, :3]
    with torch.no_grad():
        distance = stable_distance(pred_xyz, truth_xyz)
        pred_nearest, pred_match = distance.min(dim=1)
        truth_nearest, truth_match = distance.min(dim=0)
    forward = F.smooth_l1_loss(pred_xyz, truth_xyz[pred_match], reduction="none").mean(dim=1)
    backward = F.smooth_l1_loss(pred_xyz[truth_match], truth_xyz, reduction="none").mean(dim=1)
    if completion_only and bool(config.get("completion_geometry_unweighted", True)):
        geometry = forward.mean() + backward.mean()
    else:
        geometry = (forward * probability).sum() / probability.sum().clamp_min(1.0) + backward.mean()
    missing_geometry = backward[missing].mean() if bool(missing.any()) else backward.sum() * 0.0
    matched = truth[pred_match]
    scale = F.smooth_l1_loss(prediction["log_scale"][batch_index, pred_mask].float()[pred_pick], matched[:, 3:6])
    opacity = F.l1_loss(prediction["opacity"][batch_index, pred_mask].float()[pred_pick], matched[:, 6:7])
    color = F.l1_loss(prediction["rgb"][batch_index, pred_mask].float()[pred_pick], matched[:, 7:10])
    quaternion = 1.0 - torch.abs(
        (prediction["quaternion"][batch_index, pred_mask].float()[pred_pick] * matched[:, 10:14]).sum(dim=1)
    ).mean()
    desired_source = (
        target_missing_count[branch]
        if completion_only and target_missing_count is not None
        else target_count[branch]
    )
    desired = desired_source.float().clamp(0, len(all_probability))
    count = F.smooth_l1_loss(prediction["predicted_log_count"][batch_index, branch].float(), torch.log1p(desired))
    presence_count = (all_probability.sum() - desired).abs() / max(1, len(all_probability))
    matched_presence = -torch.log(probability[truth_match].clamp_min(1e-5)).mean()
    presence_temperature = float(config.get("presence_distance_temperature", 0.15))
    presence_target = torch.exp(-pred_nearest.detach() / presence_temperature).clamp(0, 1)
    presence_geometry = F.binary_cross_entropy_with_logits(
        prediction["presence_logit"][batch_index, pred_mask].float()[pred_pick],
        presence_target,
    )
    child_index = torch.arange(len(all_probability), device=probability.device) % int(config["children_per_root"])
    split_logit = prediction["split_logit"][batch_index, pred_mask].float()
    split_consistency = F.binary_cross_entropy_with_logits(
        split_logit[child_index > 0], all_probability.detach()[child_index > 0]
    )
    loss = (
        float(config["geometry_weight"]) * geometry
        + float(config["missing_geometry_weight"]) * missing_geometry
        + float(config["scale_weight"]) * scale
        + float(config["opacity_weight"]) * opacity
        + float(config["color_weight"]) * color
        + float(config["quaternion_weight"]) * quaternion
        + float(config["count_weight"]) * count
        + float(config["presence_count_weight"]) * presence_count
        + float(config["matched_presence_weight"]) * matched_presence
        + float(config["split_consistency_weight"]) * split_consistency
        + float(config.get("presence_geometry_weight", 0.0)) * presence_geometry
    )
    return loss, {
        "chamfer": float((pred_nearest.mean() + truth_nearest.mean()).detach()),
        "coverage_p95": float(torch.quantile(truth_nearest, 0.95).detach()),
        "missing_coverage_p95": float(torch.quantile(truth_nearest[missing], 0.95).detach()) if bool(missing.any()) else 0.0,
        "predicted_presence": float(all_probability.sum().detach()),
        "target_count": float(desired.detach()),
        "opacity_l1": float(opacity.detach()),
        "color_l1": float(color.detach()),
    }


@torch.no_grad()
def residual_union_metrics(
    prediction, source, target, target_branch, target_missing, config, batch_index=0,
):
    pred_mask = prediction["branch_id"][batch_index] == 0
    pred_indices = torch.nonzero(pred_mask, as_tuple=False)[:, 0]
    presence = torch.sigmoid(prediction["presence_logit"][batch_index, pred_mask].float())
    predicted_count = int(
        prediction["predicted_log_count"][batch_index, 0]
        .float().exp().sub(1).clamp(0, len(pred_indices)).item()
    )
    top = torch.topk(presence, max(1, predicted_count)).indices
    completion_xyz = prediction["xyz"][batch_index, pred_indices[top]].float()
    source_xyz = source[source[:, 14] > 0.5, :3].float()
    truth_mask = target_branch == 0
    truth_xyz = target[truth_mask, :3].float()
    missing = target_missing[truth_mask]
    maximum_pred = int(config.get("match_pred_points", 3072))
    maximum_truth = int(config.get("match_target_points", 4096))
    source_n = max(1, maximum_pred // 2)
    completion_n = max(1, maximum_pred - source_n)
    source_pick = torch.linspace(0, len(source_xyz) - 1, min(source_n, len(source_xyz)), device=source_xyz.device).round().long()
    completion_pick = torch.linspace(0, len(completion_xyz) - 1, min(completion_n, len(completion_xyz)), device=completion_xyz.device).round().long()
    predicted_xyz = torch.cat((source_xyz[source_pick], completion_xyz[completion_pick]))
    truth_pick = torch.linspace(0, len(truth_xyz) - 1, min(maximum_truth, len(truth_xyz)), device=truth_xyz.device).round().long()
    truth_xyz = truth_xyz[truth_pick]
    missing = missing[truth_pick]
    distance = stable_distance(predicted_xyz, truth_xyz)
    pred_nearest = distance.min(dim=1).values
    truth_nearest = distance.min(dim=0).values
    overlap = stable_distance(completion_xyz[completion_pick], source_xyz[source_pick]).min(dim=1).values
    return {
        "union_chamfer": float(pred_nearest.mean() + truth_nearest.mean()),
        "union_coverage_p95": float(torch.quantile(truth_nearest, 0.95)),
        "union_missing_coverage_p95": (
            float(torch.quantile(truth_nearest[missing], 0.95)) if bool(missing.any()) else 0.0
        ),
        "completion_overlap_fraction": float(
            (overlap < float(config.get("completion_overlap_radius", 0.04))).float().mean()
        ),
        "active_completion_count": float(predicted_count),
    }


def canonical_cameras(device, view_count=6):
    rotations = torch.tensor(
        [
            [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
            [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
            [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
            [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
            [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
            [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        ],
        device=device,
        dtype=torch.float32,
    )[:view_count]
    viewmats = torch.eye(4, device=device)[None].repeat(len(rotations), 1, 1)
    viewmats[:, :3, :3] = rotations
    viewmats[:, 2, 3] = 4.0
    return viewmats


def image_dssim(prediction, target):
    prediction = prediction.permute(0, 3, 1, 2)
    target = target.permute(0, 3, 1, 2)
    mu_x = F.avg_pool2d(prediction, 3, 1, 1)
    mu_y = F.avg_pool2d(target, 3, 1, 1)
    sigma_x = F.avg_pool2d(prediction.square(), 3, 1, 1) - mu_x.square()
    sigma_y = F.avg_pool2d(target.square(), 3, 1, 1) - mu_y.square()
    sigma_xy = F.avg_pool2d(prediction * target, 3, 1, 1) - mu_x * mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    return 0.5 * (1.0 - ssim.mean())


def canonical_render_loss(
    prediction, target, target_branch, config, include_background,
    source=None, residual_object=False,
):
    from gsplat import rasterization

    size = int(config.get("render_distill_size", 80))
    viewmats = canonical_cameras(target.device, int(config.get("render_view_count", 6)))
    focal = 0.80 * size
    intrinsics = target.new_tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]]
    )[None].repeat(len(viewmats), 1, 1)
    if include_background:
        truth_mask = torch.ones_like(target_branch, dtype=torch.bool)
        pred_mask = torch.ones_like(prediction["branch_id"][0], dtype=torch.bool)
    else:
        truth_mask = target_branch == 0
        pred_mask = prediction["branch_id"][0] == 0
    truth = target[truth_mask].float()
    presence = torch.sigmoid(prediction["presence_logit"][0, pred_mask].float())
    if residual_object and not include_background:
        selected = torch.nonzero(pred_mask, as_tuple=False)[:, 0]
        selected_presence = presence
    else:
        predicted_count = int(
            prediction["predicted_log_count"][0].exp().sub(1).sum().detach().clamp(32, int(pred_mask.sum())).item()
            if include_background
            else prediction["predicted_log_count"][0, 0].exp().sub(1).detach().clamp(32, int(pred_mask.sum())).item()
        )
        top = torch.topk(presence, predicted_count).indices
        selected = torch.nonzero(pred_mask, as_tuple=False)[:, 0][top]
        selected_presence = presence[top]
    with torch.no_grad():
        teacher_rgb, teacher_alpha, _ = rasterization(
            means=truth[:, :3],
            quats=truth[:, 10:14],
            scales=torch.exp(truth[:, 3:6]).clamp(1e-5, 3.0),
            opacities=truth[:, 6].clamp(1e-5, 1.0 - 1e-5),
            colors=truth[:, 7:10],
            viewmats=viewmats,
            Ks=intrinsics,
            width=size,
            height=size,
            sh_degree=None,
            near_plane=0.01,
            far_plane=30.0,
        )
    predicted_means = prediction["xyz"][0, selected].float().detach()
    predicted_quats = prediction["quaternion"][0, selected].float().detach()
    predicted_scales = torch.exp(
        prediction["log_scale"][0, selected].float().detach()
    ).clamp(1e-5, 3.0)
    predicted_opacities = (
        prediction["opacity"][0, selected, 0].float() * selected_presence
    ).clamp(1e-5, 1.0 - 1e-5)
    predicted_colors = prediction["rgb"][0, selected].float()
    if residual_object and not include_background:
        if source is None:
            raise ValueError("residual object rendering requires visible source splats")
        source_object = source[source[:, 14] > 0.5].float()
        predicted_means = torch.cat((source_object[:, :3], predicted_means))
        predicted_quats = torch.cat((source_object[:, 10:14], predicted_quats))
        predicted_scales = torch.cat(
            (torch.exp(source_object[:, 3:6]).clamp(1e-5, 3.0), predicted_scales)
        )
        predicted_opacities = torch.cat(
            (source_object[:, 6].clamp(1e-5, 1.0 - 1e-5), predicted_opacities)
        )
        predicted_colors = torch.cat((source_object[:, 7:10], predicted_colors))
    rendered_rgb, rendered_alpha, _ = rasterization(
        # Direct 3D losses supervise geometry.  Detaching covariance inputs
        # avoids the known singular gsplat gradients while render loss closes
        # the transparent-point and wrong-colour shortcuts.
        means=predicted_means,
        quats=predicted_quats,
        scales=predicted_scales,
        opacities=predicted_opacities,
        colors=predicted_colors,
        viewmats=viewmats,
        Ks=intrinsics,
        width=size,
        height=size,
        sh_degree=None,
        near_plane=0.01,
        far_plane=30.0,
    )
    rgb = F.l1_loss(rendered_rgb[..., :3], teacher_rgb[..., :3])
    alpha = F.l1_loss(rendered_alpha, teacher_alpha)
    dssim = image_dssim(rendered_rgb[..., :3], teacher_rgb[..., :3])
    return rgb, alpha, dssim


def compute_loss(model, sample, config, device, posterior=True, render_distill=False):
    samples = sample if isinstance(sample, list) else [sample]
    source = torch.stack([item["source"] for item in samples]).to(device, non_blocking=True)
    target = torch.stack([item["target"] for item in samples]).to(device, non_blocking=True)
    target_branch = torch.stack([item["target_branch"] for item in samples]).to(device, non_blocking=True)
    target_missing = torch.stack([item["target_missing"] for item in samples]).to(device, non_blocking=True)
    target_count = torch.stack([item["target_count"] for item in samples]).to(device, non_blocking=True)
    target_missing_count = torch.stack(
        [item["target_missing_count"] for item in samples]
    ).to(device, non_blocking=True)
    context = torch.stack([item["context"] for item in samples]).to(device, non_blocking=True)
    prior_latent = model.encode_prior(source, context)
    prediction = model.decode(prior_latent)
    residual_object = bool(config.get("residual_object_completion", False))
    object_rows = [
        branch_loss(
            prediction, target[index], target_branch[index], target_missing[index],
            target_count[index], 0, config, batch_index=index,
            completion_only=residual_object,
            target_missing_count=target_missing_count[index],
        )
        for index in range(len(samples))
    ]
    background_rows = [
        branch_loss(
            prediction, target[index], target_branch[index], target_missing[index],
            target_count[index], 1, config, batch_index=index,
        )
        for index in range(len(samples))
    ]
    object_loss = torch.stack([row[0] for row in object_rows]).mean()
    background_loss = torch.stack([row[0] for row in background_rows]).mean()
    object_metrics = {
        key: float(np.mean([row[1][key] for row in object_rows]))
        for key in object_rows[0][1]
    }
    if residual_object:
        union_rows = [
            residual_union_metrics(
                prediction, source[index], target[index], target_branch[index],
                target_missing[index], config, batch_index=index,
            )
            for index in range(len(samples))
        ]
        object_metrics.update(
            {
                key: float(np.mean([row[key] for row in union_rows]))
                for key in union_rows[0]
            }
        )
    background_metrics = {
        key: float(np.mean([row[1][key] for row in background_rows]))
        for key in background_rows[0][1]
    }
    latent_loss = object_loss * 0.0
    posterior_loss = object_loss * 0.0
    if posterior:
        posterior_latent = model.encode_posterior(target, context)
        latent_loss = F.smooth_l1_loss(prior_latent, posterior_latent.detach())
        posterior_prediction = model.decode(posterior_latent)
        posterior_losses = []
        for index in range(len(samples)):
            posterior_object, _ = branch_loss(
                posterior_prediction, target[index], target_branch[index], target_missing[index],
                target_count[index], 0, config, batch_index=index,
                completion_only=residual_object,
                target_missing_count=target_missing_count[index],
            )
            posterior_background, _ = branch_loss(
                posterior_prediction, target[index], target_branch[index], target_missing[index],
                target_count[index], 1, config, batch_index=index,
            )
            posterior_losses.append(
                posterior_object + float(config["background_weight"]) * posterior_background
            )
        posterior_loss = torch.stack(posterior_losses).mean()
    object_render = [object_loss * 0.0] * 3
    scene_render = [object_loss * 0.0] * 3
    if render_distill:
        object_render = canonical_render_loss(
            prediction, target[0], target_branch[0], config, include_background=False,
            source=source[0], residual_object=residual_object,
        )
        if bool(config.get("render_background", True)):
            scene_render = canonical_render_loss(
                prediction, target[0], target_branch[0], config, include_background=True
            )
    total = (
        object_loss
        + float(config["background_weight"]) * background_loss
        + float(config["latent_alignment_weight"]) * latent_loss
        + float(config["posterior_reconstruction_weight"]) * posterior_loss
        + float(config.get("render_object_rgb_weight", 0.0)) * object_render[0]
        + float(config.get("render_object_alpha_weight", 0.0)) * object_render[1]
        + float(config.get("render_object_dssim_weight", 0.0)) * object_render[2]
        + float(config.get("render_scene_rgb_weight", 0.0)) * scene_render[0]
        + float(config.get("render_scene_alpha_weight", 0.0)) * scene_render[1]
        + float(config.get("render_scene_dssim_weight", 0.0)) * scene_render[2]
    )
    return total, {
        "loss": float(total.detach()),
        "latent_l1": float(latent_loss.detach()),
        "object": object_metrics,
        "background": background_metrics,
        "object_render_rgb": float(object_render[0].detach()),
        "object_render_alpha": float(object_render[1].detach()),
        "object_render_dssim": float(object_render[2].detach()),
        "scene_render_rgb": float(scene_render[0].detach()),
        "scene_render_alpha": float(scene_render[1].detach()),
        "scene_render_dssim": float(scene_render[2].detach()),
    }


def aggregate(rows):
    if not rows:
        return {}
    keys = [
        "loss", "latent_l1", "object_chamfer", "object_coverage_p95",
        "object_missing_coverage_p95", "background_chamfer",
        "background_coverage_p95", "background_missing_coverage_p95",
        "object_render_rgb", "object_render_alpha", "object_render_dssim",
        "scene_render_rgb", "scene_render_alpha", "scene_render_dssim",
    ]
    for key in (
        "object_union_chamfer", "object_union_coverage_p95",
        "object_union_missing_coverage_p95", "object_completion_overlap_fraction",
        "object_active_completion_count",
    ):
        if key in rows[0]:
            keys.append(key)
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def flatten_metrics(metrics):
    row = {
        key: value for key, value in metrics.items()
        if key not in ("object", "background")
    }
    for branch in ("object", "background"):
        row.update({f"{branch}_{key}": value for key, value in metrics[branch].items()})
    return row


def save_checkpoint(
    path, model, optimizer, scheduler, step, trace, config,
    best_score, best_metrics, bad_validations,
):
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "trace": trace,
            "config": config,
            "best_score": best_score,
            "best_metrics": best_metrics,
            "bad_validations": bad_validations,
        },
        path,
    )


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    train_records = list(protocol["train_scenes"][: int(config["train_scenes"])])
    validation_records = list(protocol["validation_scenes"][: int(config["validation_scenes"])])
    if args.smoke_only:
        train_records = train_records[:2]
        validation_records = validation_records[:1]
        config["maximum_steps"] = 2
        config["validation_every"] = 1
        config["minimum_steps"] = 0
        config["validation_condition_counts"] = [1]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    subset_lists_file = args.output / "frozen_protocol_subset_lists.json"
    frozen_frame_count = write_frozen_subset_list(
        subset_lists_file, train_records + validation_records
    )
    print(
        f"[protocol-index] path={subset_lists_file} frames={frozen_frame_count} "
        "blind_accessed=false",
        flush=True,
    )
    dataset = FullSceneTeacherDataset(
        args.uco3d_root,
        train_records + validation_records,
        subset_lists_file,
    )
    model = VisibilityConditionedTeacherTransformer(
        point_dim=16,
        context_dim=4,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        heads=int(config["heads"]),
        encoder_depth=int(config["encoder_depth"]),
        decoder_depth=int(config["decoder_depth"]),
        object_roots=int(config["object_roots"]),
        background_roots=int(config["background_roots"]),
        children_per_root=int(config["children_per_root"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), amsgrad=True,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["maximum_steps"]), eta_min=float(config["minimum_learning_rate"])
    )
    trace = []
    start_step = 0
    best_score = float("inf")
    best_metrics = {
        "object_missing": float("inf"),
        "object_geometry": float("inf"),
        "object_render": float("inf"),
        "background_geometry": float("inf"),
    }
    bad_validations = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        trace = checkpoint.get("trace", [])
        start_step = int(checkpoint["step"])
        best_score = float(checkpoint.get("best_score", best_score))
        best_metrics.update(checkpoint.get("best_metrics", {}))
        bad_validations = int(checkpoint.get("bad_validations", 0))

    cache = {}
    condition_counts = [int(value) for value in config["condition_counts"]]
    probabilities = [float(value) for value in config["condition_probabilities"]]
    policies = ["clustered", "distributed"]
    object_chamfer_key = (
        "object_union_chamfer"
        if bool(config.get("residual_object_completion", False))
        else "object_chamfer"
    )
    object_missing_key = (
        "object_union_missing_coverage_p95"
        if bool(config.get("residual_object_completion", False))
        else "object_missing_coverage_p95"
    )

    def cached_case(record, k, policy):
        key = (record["sequence_name"], int(k), policy)
        if key not in cache:
            sample = prepare_case(dataset, record, k, policy, config, device)
            if sample is not None:
                cache[key] = {
                    name: value.cpu().pin_memory() if torch.is_tensor(value) else value
                    for name, value in sample.items()
                }
        return cache.get(key)

    validation_cases = []

    def validate(step):
        if not validation_cases:
            print("[validation-cache] building fixed internal cases", flush=True)
            for record in validation_records:
                for k in config["validation_condition_counts"]:
                    for policy in policies:
                        sample = cached_case(record, int(k), policy)
                        if sample is not None:
                            validation_cases.append(sample)
        model.eval()
        rows = []
        with torch.no_grad():
            for index, sample in enumerate(validation_cases):
                with torch.autocast(device_type="cuda", dtype=dtype):
                    _, metrics = compute_loss(
                        model, sample, config, device, posterior=False,
                        render_distill=True,
                    )
                row = {
                    "step": step, "scene": sample["scene"], "k": sample["k"],
                    "policy": sample["policy"], **flatten_metrics(metrics),
                }
                rows.append(row)
                print(
                    f"[val {index + 1}/{len(validation_cases)}] scene={row['scene']} K={row['k']} "
                    f"policy={row['policy']} obj_ch={row['object_chamfer']:.4f} "
                    f"obj_miss_p95={row['object_missing_coverage_p95']:.4f} "
                    f"bg_ch={row['background_chamfer']:.4f}", flush=True,
                )
        model.train()
        result = aggregate(rows)
        score = (
            result[object_chamfer_key]
            + 1.5 * result[object_missing_key]
            + float(config["early_stop_background_score_weight"]) * result["background_chamfer"]
            + float(config["early_stop_render_score_weight"]) * result["object_render_alpha"]
        )
        return rows, result, score

    started = time.perf_counter()
    model.train()
    maximum_steps = int(config["maximum_steps"])
    minimum_steps = int(config["minimum_steps"])
    validation_every = int(config["validation_every"])
    posterior_every = int(config["posterior_every"])
    render_every = int(config["render_every"])
    batch_size = int(config.get("batch_size", 1))
    stopped_early = False
    for step in range(start_step, maximum_steps):
        samples = []
        for batch_index in range(batch_size):
            record = train_records[(step * batch_size + batch_index) % len(train_records)]
            k = random.choices(condition_counts, weights=probabilities, k=1)[0]
            policy = random.choice(policies)
            prepared = cached_case(record, k, policy)
            if prepared is not None:
                samples.append(prepared)
        if not samples:
            continue
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            loss, metrics = compute_loss(
                model, samples, config, device,
                posterior=((step + 1) % posterior_every == 0),
                render_distill=((step + 1) % render_every == 0),
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step + 1}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        if not torch.isfinite(grad):
            raise FloatingPointError(f"non-finite gradient at step {step + 1}")
        optimizer.step(); scheduler.step()
        row = {
            "step": step + 1,
            "scene": ",".join(item["scene"] for item in samples),
            "k": ",".join(str(item["k"]) for item in samples),
            "policy": ",".join(item["policy"] for item in samples),
            "batch_size": len(samples), "grad_norm": float(grad),
            "lr": float(optimizer.param_groups[0]["lr"]),
            "foreground_missing_fraction": float(np.mean([item["foreground_missing_fraction"] for item in samples])),
            "background_missing_fraction": float(np.mean([item["background_missing_fraction"] for item in samples])),
            **flatten_metrics(metrics),
        }
        trace.append(row)
        print(
            f"[train {step + 1}/{maximum_steps}] scene={row['scene']} K={row['k']} "
            f"policy={row['policy']} loss={row['loss']:.4f} "
            f"obj_ch={row['object_chamfer']:.4f} obj_miss_p95={row['object_missing_coverage_p95']:.4f} "
            f"bg_ch={row['background_chamfer']:.4f} grad={row['grad_norm']:.2f}", flush=True,
        )
        if (step + 1) % int(config["checkpoint_every"]) == 0:
            save_checkpoint(
                args.output / "last.pt", model, optimizer, scheduler,
                step + 1, trace, config, best_score, best_metrics, bad_validations,
            )
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        if (step + 1) % validation_every == 0 or step + 1 == maximum_steps:
            rows, aggregate_validation, score = validate(step + 1)
            payload = {
                "step": step + 1,
                "score": score,
                "aggregate": aggregate_validation,
                "rows": rows,
                "test_split_accessed": False,
            }
            (args.output / "validation_latest.json").write_text(json.dumps(payload, indent=2) + "\n")
            delta = float(config["early_stop_min_delta"])
            improved_composite = score < best_score - delta
            if improved_composite:
                best_score = score
            current_metrics = {
                "object_missing": aggregate_validation[object_missing_key],
                "object_geometry": aggregate_validation[object_chamfer_key],
                "object_render": (
                    aggregate_validation["object_render_alpha"]
                    + aggregate_validation["object_render_dssim"]
                ),
                "background_geometry": aggregate_validation["background_chamfer"],
            }
            improved_metrics = []
            for name, value in current_metrics.items():
                if value < best_metrics[name] - delta:
                    best_metrics[name] = value
                    improved_metrics.append(name)
            improved_any = improved_composite or bool(improved_metrics)
            if improved_any:
                bad_validations = 0
            else:
                bad_validations += 1
            if improved_composite:
                save_checkpoint(
                    args.output / "best_composite.pt", model, optimizer, scheduler,
                    step + 1, trace, config, best_score, best_metrics, bad_validations,
                )
            for name in improved_metrics:
                save_checkpoint(
                    args.output / f"best_{name}.pt", model, optimizer, scheduler,
                    step + 1, trace, config, best_score, best_metrics, bad_validations,
                )
            print(
                f"[validation-summary] step={step + 1} score={score:.5f} best={best_score:.5f} "
                f"improved={','.join(improved_metrics) if improved_metrics else 'none'} "
                f"bad={bad_validations}/{int(config['early_stop_patience'])}", flush=True,
            )
            if step + 1 >= minimum_steps and bad_validations >= int(config["early_stop_patience"]):
                stopped_early = True
                break

    final_step = trace[-1]["step"] if trace else start_step
    validation_rows, aggregate_validation, final_score = validate(final_step)
    save_checkpoint(
        args.output / "last.pt", model, optimizer, scheduler, final_step,
        trace, config, best_score, best_metrics, bad_validations,
    )
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    paired = {
        "protocol": "uco3d_teacher_visibility_completion_v1",
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "rows": validation_rows,
        "aggregate": aggregate_validation,
    }
    (args.output / "paired_validation.json").write_text(json.dumps(paired, indent=2) + "\n")
    summary = {
        "stage": "teacher_visibility_conditioned_complete_scene_v1",
        "completed": True,
        "stopped_early": stopped_early,
        "steps": final_step,
        "maximum_steps": maximum_steps,
        "train_scenes": len(train_records),
        "validation_scenes": len(validation_records),
        "validation_cases": len(validation_rows),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "elapsed_seconds": time.perf_counter() - started,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "final_score": final_score,
        "aggregate": aggregate_validation,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
