#!/usr/bin/env python3
"""Audit whether the fixed spherical object queries can express teacher complements."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

import train_visibility_complement_field as train
from teacher_3d_complement import (
    deterministic_spatial_sample,
    projected_visibility,
)
from train_anisotropic_real_k import align_dataset_cameras, balanced_validation_records
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--scenes-per-split", type=int, default=4)
    return parser.parse_args()


def scalar_stats(values: list[float]) -> dict:
    finite = [value for value in values if math.isfinite(value)]
    if not finite:
        return {key: float("nan") for key in ("mean", "median", "min", "max")}
    return {
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "min": min(finite),
        "max": max(finite),
    }


@torch.no_grad()
def audit_sample(model, field, sample, config, device, dtype):
    prediction, tokens = train.forward_real_k(model, sample["input"], device, dtype)
    _, _, _, frame, raw = train.decode_field(field, prediction, tokens, sample, config)
    _, _, alignment, similarity = align_dataset_cameras(
        prediction, sample, frame, device, return_similarity=True
    )
    splats = sample["teacher_object_gaussians"]
    cameras = sample["condition_uco3d_cameras"] + sample["target_uco3d_cameras"]
    visibility, alpha = projected_visibility(
        splats, cameras, int(config["render_size"]), device
    )
    k = sample["condition_count"]
    condition_visible = visibility[:k].any(dim=0)
    target_visible = visibility[k:].any(dim=0)
    complement = target_visible & ~condition_visible

    target_mask = F.interpolate(
        sample["target_mask"][:, None].float().to(device),
        (int(config["render_size"]), int(config["render_size"])),
        mode="nearest",
    )[:, 0] >= 0.5
    predicted_mask = alpha[k:] >= 0.5
    intersection = (predicted_mask & target_mask).flatten(1).sum(1)
    union = (predicted_mask | target_mask).flatten(1).sum(1)
    alignment_iou = float((intersection.float() / union.clamp_min(1)).mean())
    empty_rate = float((alpha[k:].flatten(1).mean(1) < 0.01).float().mean())

    indices = torch.nonzero(complement, as_tuple=False)[:, 0]
    original_count = int(indices.numel())
    indices = deterministic_spatial_sample(
        splats.means.to(device), indices, int(config["object_query_count"])
    )
    scale = similarity["scale"].to(device)
    rotation = similarity["rotation"].to(device)
    translation = similarity["translation"].to(device)
    points = splats.means.to(device)[indices]
    points = scale * (points @ rotation.T) + translation
    points = (points - frame.centre[None]) / frame.radius.clamp_min(1e-6)
    finite = torch.isfinite(points).all(dim=1) & (points.abs().amax(dim=1) < 3.0)
    points = points[finite]
    if alignment_iou < 0.5 or empty_rate > 0.5 or points.shape[0] < 8:
        return {
            "status": "skipped_teacher_quality",
            "complement_count": original_count,
            "sampled_count": int(points.shape[0]),
            "alignment_iou": alignment_iou,
            "empty_view_rate": empty_rate,
            **alignment,
        }

    directions = F.normalize(field.object_directions.to(device), dim=1)
    point_radius = torch.linalg.vector_norm(points, dim=1).clamp_min(1e-8)
    point_direction = points / point_radius[:, None]
    cosine, assignment = (point_direction @ directions.T).max(dim=1)
    angular_error = torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))

    assigned_direction = directions[assignment]
    best_radial = (points * assigned_direction).sum(dim=1).clamp(0.65, 1.10)
    local_residual = points - best_radial[:, None] * assigned_direction
    local_violation = F.relu(local_residual.abs() - 0.25).amax(dim=1)
    feasible = local_violation <= 1e-6

    predicted = raw["xyz"][raw["branch_id"] == 0]
    predicted = (predicted - frame.centre[None]) / frame.radius.clamp_min(1e-6)
    nearest_query = torch.cdist(points, predicted).min(dim=1).values

    unique_bins = torch.unique(assignment)
    colliding_points = torch.zeros_like(assignment, dtype=torch.bool)
    multi_surface_bins = 0
    for query_index in unique_bins:
        active = assignment == query_index
        if int(active.sum()) < 2:
            continue
        radius_range = point_radius[active].amax() - point_radius[active].amin()
        if float(radius_range) > 0.15:
            multi_surface_bins += 1
            colliding_points |= active

    return {
        "status": "ok",
        "complement_count": original_count,
        "sampled_count": int(points.shape[0]),
        "alignment_iou": alignment_iou,
        "empty_view_rate": empty_rate,
        "angular_error_mean_deg": float(angular_error.mean()),
        "angular_error_p95_deg": float(torch.quantile(angular_error, 0.95)),
        "query_direction_utilization": float(unique_bins.numel() / directions.shape[0]),
        "radial_mean": float(point_radius.mean()),
        "radial_p05": float(torch.quantile(point_radius, 0.05)),
        "radial_p95": float(torch.quantile(point_radius, 0.95)),
        "bounded_parameter_feasible_fraction": float(feasible.float().mean()),
        "local_violation_mean": float(local_violation.mean()),
        "nearest_current_query_mean": float(nearest_query.mean()),
        "nearest_current_query_p95": float(torch.quantile(nearest_query, 0.95)),
        "multi_surface_bin_fraction": float(multi_surface_bins / max(int(unique_bins.numel()), 1)),
        "multi_surface_point_fraction": float(colliding_points.float().mean()),
        **alignment,
    }


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    records = {
        "train": balanced_validation_records(
            protocol["train_scenes"], args.scenes_per_split
        ),
        "validation": balanced_validation_records(
            protocol["validation_scenes"], args.scenes_per_split
        ),
    }
    all_records = records["train"] + records["validation"]
    train.UCO3D_ADAPTER = UCO3DRealKAdapter(
        args.uco3d_root,
        all_records,
        image_size=518,
        load_teacher_gaussians=True,
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=Path("/root/genvggt360/outputs/stage2a_full_v4/best.pt"),
        initial_field=args.initial_field,
        initial_object_head=Path("/root/genvggt360/outputs/p3_anisotropic_real7700_v2/completion_head.pt"),
    )
    model, field, _ = train.load_model_and_field(model_args, config, device)
    model.eval()
    field.eval()

    rows = []
    for split, split_records in records.items():
        for scene_index, record in enumerate(split_records):
            for k in (1, 2, 4, 8):
                sample = train.UCO3D_ADAPTER.load_sample(
                    record,
                    step=scene_index,
                    condition_count=k,
                    target_count=int(config["target_views"]),
                    policy="distributed",
                )
                result = audit_sample(model, field, sample, config, device, dtype)
                result.update(
                    split=split,
                    scene=record["scene"],
                    condition_count=k,
                )
                rows.append(result)
                print(json.dumps(result), flush=True)
                torch.cuda.empty_cache()

    metrics = [
        "angular_error_mean_deg",
        "angular_error_p95_deg",
        "query_direction_utilization",
        "radial_mean",
        "radial_p05",
        "radial_p95",
        "bounded_parameter_feasible_fraction",
        "local_violation_mean",
        "nearest_current_query_mean",
        "nearest_current_query_p95",
        "multi_surface_bin_fraction",
        "multi_surface_point_fraction",
    ]
    aggregate = {}
    for split in ("train", "validation"):
        aggregate[split] = {}
        for k in (1, 2, 4, 8):
            selected = [
                row for row in rows
                if row["split"] == split
                and row["condition_count"] == k
                and row["status"] == "ok"
            ]
            aggregate[split][f"k{k}"] = {
                "scenes": len(selected),
                **{
                    metric: scalar_stats([row[metric] for row in selected])
                    for metric in metrics
                },
            }
    payload = {
        "blind_split_accessed": False,
        "teacher_inference_input": False,
        "parameterization": "fixed_fibonacci_direction_plus_bounded_radial_local",
        "rows": rows,
        "aggregate": aggregate,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")


if __name__ == "__main__":
    main()
