#!/usr/bin/env python3
"""Read-only counterfactual audit for object-query parameterizations.

The audit uses only predicted VGGT foreground support to define candidate
radial gauges.  The uCO3D foreground Gaussian visibility complement is used
solely as an offline evaluation target; it never enters the gauge estimate or
model input.  No model parameter is updated.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics

import torch
import torch.nn.functional as F

import train_visibility_complement_field as train
from teacher_3d_complement import deterministic_spatial_sample, projected_visibility
from train_anisotropic_real_k import align_dataset_cameras, balanced_validation_records
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


GAUGE_NAMES = ("median", "p75", "p90", "sqrt_p75_p90")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--audit-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--scenes-per-split", type=int, default=4)
    return parser.parse_args()


def scalar_stats(values: list[float]) -> dict:
    finite = [float(value) for value in values if math.isfinite(float(value))]
    if not finite:
        return {key: float("nan") for key in ("mean", "median", "min", "max")}
    return {
        "mean": statistics.fmean(finite),
        "median": statistics.median(finite),
        "min": min(finite),
        "max": max(finite),
    }


def predicted_support_scales(prediction, foreground, valid_masks, k, centre):
    """Estimate radial scales using only inference-time VGGT support."""

    xyz = prediction["gaussians"]["xyz"][0, :k].float().clone()
    side = foreground.shape[-1]
    probability = foreground.reshape(k, -1).to(xyz.device)
    valid = F.interpolate(
        valid_masks[:k, None].float().to(xyz.device),
        (side, side),
        mode="nearest",
    )[:, 0].reshape(k, -1) > 0.5
    selector = valid & (probability >= 0.52)
    points = xyz[selector]
    if points.shape[0] < 128:
        eligible = probability.masked_fill(~valid, -1.0).flatten()
        keep = min(max(128, eligible.numel() // 20), eligible.numel())
        indices = torch.topk(eligible, keep).indices
        points = xyz.reshape(-1, 3)[indices]
    if points.shape[0] > 32768:
        index = torch.linspace(
            0, points.shape[0] - 1, 32768, device=points.device
        ).long()
        points = points[index]
    radius = torch.linalg.vector_norm(points - centre[None], dim=1).clamp_min(1e-6)
    median = torch.quantile(radius, 0.50).clamp_min(1e-4)
    p75 = torch.quantile(radius, 0.75).clamp_min(1e-4)
    p90 = torch.quantile(radius, 0.90).clamp_min(1e-4)
    return {
        "median": median,
        "p75": p75,
        "p90": p90,
        "sqrt_p75_p90": torch.sqrt(p75 * p90).clamp_min(1e-4),
        "support_count": int(points.shape[0]),
    }


def split_radial_groups(radius: torch.Tensor, layers: int) -> list[torch.Tensor]:
    if layers == 1 or radius.numel() < 4:
        return [torch.ones_like(radius, dtype=torch.bool)]
    centres = torch.quantile(radius, radius.new_tensor([0.25, 0.75]))
    assignment = torch.zeros_like(radius, dtype=torch.long)
    for _ in range(8):
        assignment = (radius[:, None] - centres[None]).abs().argmin(dim=1)
        updated = []
        for layer in range(2):
            active = assignment == layer
            updated.append(
                radius[active].median() if active.any() else centres[layer]
            )
        centres = torch.stack(updated)
    groups = [assignment == layer for layer in range(2)]
    return [group for group in groups if group.any()]


def fit_directional_slots(
    points: torch.Tensor,
    directions: torch.Tensor,
    layers: int,
    radial_min: float,
    radial_max: float,
    local_bound: float,
) -> dict:
    """Oracle-fit the best bounded directional slots for a capacity audit."""

    radius = torch.linalg.vector_norm(points, dim=1).clamp_min(1e-8)
    unit = points / radius[:, None]
    cosine, assignment = (unit @ directions.T).max(dim=1)
    angular = torch.rad2deg(torch.acos(cosine.clamp(-1.0, 1.0)))
    representatives = []
    fitted_radii: dict[int, list[torch.Tensor]] = {}
    unique = torch.unique(assignment)
    for direction_index in unique.tolist():
        active = assignment == direction_index
        direction = directions[direction_index]
        values = points[active]
        projected = (values * direction).sum(dim=1).clamp_min(1e-8)
        fitted_radii[direction_index] = []
        for group in split_radial_groups(projected, layers):
            group_values = values[group]
            group_projected = projected[group]
            radial = group_projected.median().clamp(radial_min, radial_max)
            local = (group_values - radial * direction).median(dim=0).values
            local = local.clamp(-local_bound, local_bound)
            representatives.append(radial * direction + local)
            fitted_radii[direction_index].append(radial)
    representatives = torch.stack(representatives)
    nearest = torch.cdist(points, representatives).min(dim=1).values
    radial_residual = torch.empty_like(radius)
    collision_residual = []
    colliding_points = torch.zeros_like(assignment, dtype=torch.bool)
    for direction_index in unique.tolist():
        active = assignment == direction_index
        centres = torch.stack(fitted_radii[direction_index])
        residual = (radius[active, None] - centres[None]).abs().min(dim=1).values
        radial_residual[active] = residual
        if int(active.sum()) >= 2 and float(radius[active].amax() - radius[active].amin()) > 0.15:
            colliding_points |= active
            collision_residual.append(residual.mean())
    bounded = (radius >= radial_min) & (radius <= radial_max)
    return {
        "slot_count": int(representatives.shape[0]),
        "direction_utilization": float(unique.numel() / directions.shape[0]),
        "angular_error_mean_deg": float(angular.mean()),
        "angular_error_p95_deg": float(torch.quantile(angular, 0.95)),
        "teacher_radius_mean": float(radius.mean()),
        "teacher_radius_p05": float(torch.quantile(radius, 0.05)),
        "teacher_radius_p95": float(torch.quantile(radius, 0.95)),
        "radial_in_bounds_fraction": float(bounded.float().mean()),
        "surface_error_mean": float(nearest.mean()),
        "surface_error_p95": float(torch.quantile(nearest, 0.95)),
        "surface_coverage_005": float((nearest <= 0.05).float().mean()),
        "surface_coverage_010": float((nearest <= 0.10).float().mean()),
        "radial_residual_mean": float(radial_residual.mean()),
        "radial_residual_p95": float(torch.quantile(radial_residual, 0.95)),
        "multi_surface_point_fraction": float(colliding_points.float().mean()),
        "multi_surface_residual_mean": float(torch.stack(collision_residual).mean())
        if collision_residual else 0.0,
    }


@torch.no_grad()
def audit_sample(model, field, sample, config, audit_config, device, dtype):
    prediction, tokens = train.forward_real_k(model, sample["input"], device, dtype)
    _, _, foreground, frame, _ = train.decode_field(
        field, prediction, tokens, sample, config
    )
    _, _, alignment, similarity = align_dataset_cameras(
        prediction, sample, frame, device, return_similarity=True
    )
    splats = sample["teacher_object_gaussians"]
    cameras = sample["condition_uco3d_cameras"] + sample["target_uco3d_cameras"]
    visibility, alpha = projected_visibility(
        splats, cameras, int(config["render_size"]), device
    )
    k = sample["condition_count"]
    complement = visibility[k:].any(dim=0) & ~visibility[:k].any(dim=0)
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
    points = splats.means.to(device)[indices]
    points = similarity["scale"] * (points @ similarity["rotation"].T) + similarity["translation"]
    finite = torch.isfinite(points).all(dim=1)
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
    support = predicted_support_scales(
        prediction, foreground, sample["valid"], k, frame.centre
    )
    centred = points - frame.centre[None]
    fixed_points = centred / frame.radius.clamp_min(1e-6)
    results = {
        "fixed_shell": fit_directional_slots(
            fixed_points,
            directions,
            layers=1,
            radial_min=float(audit_config["fixed_radial_min"]),
            radial_max=float(audit_config["fixed_radial_max"]),
            local_bound=float(audit_config["local_bound"]),
        )
    }
    gauges = {}
    for gauge_name in GAUGE_NAMES:
        gauge = support[gauge_name]
        normalized = centred / gauge.clamp_min(1e-6)
        gauges[gauge_name] = {
            "value": float(gauge),
            "relative_to_frame_radius": float(gauge / frame.radius.clamp_min(1e-6)),
            "single_layer": fit_directional_slots(
                normalized,
                directions,
                layers=1,
                radial_min=float(audit_config["adaptive_radial_min"]),
                radial_max=float(audit_config["adaptive_radial_max"]),
                local_bound=float(audit_config["local_bound"]),
            ),
            "two_layer": fit_directional_slots(
                normalized,
                directions,
                layers=2,
                radial_min=float(audit_config["adaptive_radial_min"]),
                radial_max=float(audit_config["adaptive_radial_max"]),
                local_bound=float(audit_config["local_bound"]),
            ),
        }
    return {
        "status": "ok",
        "complement_count": original_count,
        "sampled_count": int(points.shape[0]),
        "support_count": support["support_count"],
        "alignment_iou": alignment_iou,
        "empty_view_rate": empty_rate,
        "frame_radius": float(frame.radius),
        "gauges": gauges,
        "parameterizations": results,
        **alignment,
    }


def aggregate_metric(rows, path):
    values = []
    for row in rows:
        value = row
        for key in path:
            value = value[key]
        values.append(value)
    return scalar_stats(values)


def aggregate_rows(rows):
    metrics = (
        "surface_error_mean",
        "surface_error_p95",
        "surface_coverage_005",
        "surface_coverage_010",
        "radial_in_bounds_fraction",
        "radial_residual_mean",
        "radial_residual_p95",
        "multi_surface_point_fraction",
        "multi_surface_residual_mean",
        "direction_utilization",
        "teacher_radius_mean",
    )
    aggregate = {}
    for split in ("train", "validation"):
        aggregate[split] = {}
        for k in (1, 2, 4, 8):
            selected = [
                row for row in rows
                if row["status"] == "ok"
                and row["split"] == split
                and row["condition_count"] == k
            ]
            block = {"scenes": len(selected), "fixed_shell": {}}
            for metric in metrics:
                block["fixed_shell"][metric] = aggregate_metric(
                    selected, ("parameterizations", "fixed_shell", metric)
                )
            block["gauges"] = {}
            for gauge in GAUGE_NAMES:
                entry = {
                    "value": aggregate_metric(selected, ("gauges", gauge, "value")),
                    "relative_to_frame_radius": aggregate_metric(
                        selected, ("gauges", gauge, "relative_to_frame_radius")
                    ),
                }
                for layers in ("single_layer", "two_layer"):
                    entry[layers] = {
                        metric: aggregate_metric(
                            selected, ("gauges", gauge, layers, metric)
                        )
                        for metric in metrics
                    }
                block["gauges"][gauge] = entry
            aggregate[split][f"k{k}"] = block

    scale_stability = {}
    for split in ("train", "validation"):
        scale_stability[split] = {}
        scenes = sorted({row["scene"] for row in rows if row["split"] == split})
        for gauge in GAUGE_NAMES:
            log_ranges = []
            cvs = []
            for scene in scenes:
                values = [
                    row["gauges"][gauge]["value"] for row in rows
                    if row["status"] == "ok" and row["split"] == split
                    and row["scene"] == scene
                ]
                if len(values) < 2:
                    continue
                tensor = torch.tensor(values)
                log_ranges.append(float(torch.log(tensor.max() / tensor.min())))
                cvs.append(float(tensor.std(unbiased=False) / tensor.mean().clamp_min(1e-6)))
            scale_stability[split][gauge] = {
                "log_max_min": scalar_stats(log_ranges),
                "coefficient_of_variation": scalar_stats(cvs),
            }
    return aggregate, scale_stability


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    audit_config = json.loads(args.audit_config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    records = {
        "train": balanced_validation_records(
            protocol["train_scenes"], args.scenes_per_split
        ),
        "validation": balanced_validation_records(
            protocol["validation_scenes"], args.scenes_per_split
        ),
    }
    train.UCO3D_ADAPTER = UCO3DRealKAdapter(
        args.uco3d_root,
        records["train"] + records["validation"],
        image_size=518,
        load_teacher_gaussians=True,
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=Path("/root/genvggt360/outputs/stage2a_full_v4/best.pt"),
        initial_field=args.initial_field,
        initial_object_head=Path(
            "/root/genvggt360/outputs/p3_anisotropic_real7700_v2/completion_head.pt"
        ),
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
                result = audit_sample(
                    model, field, sample, config, audit_config, device, dtype
                )
                result.update(
                    split=split,
                    scene=record["scene"],
                    condition_count=k,
                )
                rows.append(result)
                print(json.dumps(result), flush=True)
                torch.cuda.empty_cache()

    aggregate, scale_stability = aggregate_rows(rows)
    payload = {
        "blind_split_accessed": False,
        "model_weights_updated": False,
        "teacher_inference_input": False,
        "gauge_uses_only_vggt_predicted_foreground": True,
        "audit_config": audit_config,
        "rows": rows,
        "aggregate": aggregate,
        "scale_stability": scale_stability,
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    (args.output / "audit_config.json").write_text(
        json.dumps(audit_config, indent=2) + "\n"
    )
    print("SUMMARY_READY", flush=True)


if __name__ == "__main__":
    main()
