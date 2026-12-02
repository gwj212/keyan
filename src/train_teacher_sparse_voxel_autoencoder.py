#!/usr/bin/env python3
"""Train a local-anchor sparse-voxel Teacher Gaussian autoencoder."""

from __future__ import annotations

import argparse
import json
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
from teacher_sparse_voxel_transformer import TeacherSparseVoxelTransformer
from train_teacher_latent_autoencoder import TeacherDataset, choose_records
from uco3d_real_k_adapter import load_uco3d_protocol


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


def quaternion_to_matrix(quaternion: torch.Tensor) -> torch.Tensor:
    quaternion = F.normalize(quaternion.float(), dim=-1, eps=1e-8)
    w, x, y, z = quaternion.unbind(-1)
    return torch.stack(
        (
            1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
            2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
            2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y),
        ),
        dim=-1,
    ).reshape(quaternion.shape[:-1] + (3, 3))


@torch.no_grad()
def prepare_teacher(splats, maximum_points: int, device):
    if splats is None or len(splats) < 32:
        return None
    active = torch.isfinite(splats.means).all(dim=1)
    active &= torch.sigmoid(splats.opacities.flatten()) > 0.02
    indices = torch.nonzero(active, as_tuple=False)[:, 0]
    if indices.numel() < 32:
        return None
    indices = deterministic_spatial_sample(splats.means, indices, maximum_points)
    xyz = splats.means[indices].float()
    center = xyz.median(dim=0).values
    radius = torch.quantile(torch.linalg.vector_norm(xyz - center, dim=1), 0.95)
    radius = radius.clamp_min(1e-4)
    xyz = ((xyz - center) / radius).clamp(-1.5, 1.5)
    log_scale = (splats.scales[indices].float() - torch.log(radius)).clamp(-9.0, 1.0)
    opacity = torch.sigmoid(splats.opacities[indices].float()).reshape(-1, 1)
    rgb = (0.5 + SH0 * splats.sh0[indices].float()).clamp(0.0, 1.0)
    quaternion = F.normalize(splats.quats[indices].float(), dim=-1, eps=1e-8)
    rotation = quaternion_to_matrix(quaternion)
    minimum_axis = torch.argmin(log_scale, dim=1)
    normal = rotation[
        torch.arange(rotation.shape[0]), :, minimum_axis
    ]
    normal = F.normalize(normal, dim=-1, eps=1e-8)
    features = torch.cat((xyz, log_scale, opacity, rgb, normal), dim=1)
    return {
        "features": features.to(device, non_blocking=True),
        "xyz": xyz.to(device, non_blocking=True),
        "log_scale": log_scale.to(device, non_blocking=True),
        "opacity": opacity.to(device, non_blocking=True),
        "rgb": rgb.to(device, non_blocking=True),
        "quaternion": quaternion.to(device, non_blocking=True),
        "normal": normal.to(device, non_blocking=True),
        "center": center,
        "radius": radius,
    }


@torch.no_grad()
def voxel_targets(teacher, resolution: int, extent: float):
    xyz = teacher["xyz"]
    coordinates = torch.floor(
        (xyz + extent) / (2.0 * extent) * resolution
    ).long().clamp(0, resolution - 1)
    linear = (
        coordinates[:, 0] * resolution * resolution
        + coordinates[:, 1] * resolution
        + coordinates[:, 2]
    )
    voxel_count = resolution ** 3
    counts = torch.bincount(linear, minlength=voxel_count).float()
    occupancy = counts > 0
    safe_count = counts.clamp_min(1.0)[:, None]

    def average(values):
        output = values.new_zeros((voxel_count, values.shape[1]))
        output.index_add_(0, linear, values)
        return output / safe_count

    mean_xyz = average(xyz)
    mean_scale = average(teacher["log_scale"])
    mean_opacity = average(teacher["opacity"])
    mean_rgb = average(teacher["rgb"])
    mean_normal = F.normalize(average(teacher["normal"]), dim=-1, eps=1e-6)
    # Pick a real Teacher quaternion per occupied voxel; quaternion averaging
    # is ill-defined because q and -q represent the same rotation.
    order = torch.argsort(linear, stable=True)
    ordered_linear = linear[order]
    first = torch.ones_like(ordered_linear, dtype=torch.bool)
    first[1:] = ordered_linear[1:] != ordered_linear[:-1]
    representative = order[first]
    representative_voxel = linear[representative]
    quaternion = xyz.new_zeros((voxel_count, 4))
    quaternion[:, 0] = 1.0
    quaternion[representative_voxel] = teacher["quaternion"][representative]
    density = torch.log1p(counts) / torch.log1p(counts.max().clamp_min(1.0))
    return {
        "occupancy": occupancy,
        "density": density,
        "xyz": mean_xyz,
        "log_scale": mean_scale,
        "opacity": mean_opacity,
        "rgb": mean_rgb,
        "quaternion": quaternion,
        "normal": mean_normal,
        "occupied_count": int(occupancy.sum()),
    }


def balanced_occupancy_loss(logits, target):
    positive = target.float().sum().clamp_min(1.0)
    negative = target.numel() - positive
    positive_weight = (negative / positive).clamp(1.0, 20.0)
    return F.binary_cross_entropy_with_logits(
        logits, target.float(), pos_weight=positive_weight
    )


def multiscale_occupancy_loss(logits, target, resolution):
    prediction = logits.reshape(1, 1, resolution, resolution, resolution)
    truth = target.float().reshape(1, 1, resolution, resolution, resolution)
    losses = []
    for _ in range(2):
        prediction = F.max_pool3d(prediction, 2, stride=2)
        truth = F.max_pool3d(truth, 2, stride=2)
        losses.append(balanced_occupancy_loss(prediction.flatten(), truth.flatten() > 0.5))
    return sum(losses) / len(losses)


def sampled_chamfer(prediction, targets, maximum=2048):
    count = int(targets["occupancy"].sum())
    selected_count = min(count, maximum)
    predicted_index = torch.topk(
        prediction["occupancy_logits"][0], selected_count
    ).indices
    target_index = torch.nonzero(targets["occupancy"], as_tuple=False)[:, 0]
    if target_index.numel() > maximum:
        choice = torch.linspace(
            0, target_index.numel() - 1, maximum, device=target_index.device
        ).round().long()
        target_index = target_index[choice]
    pred_xyz = prediction["xyz"][0, predicted_index].float()
    target_xyz = targets["xyz"][target_index].float()
    distance = torch.cdist(pred_xyz, target_xyz)
    return (
        distance.min(dim=1).values.mean() + distance.min(dim=0).values.mean(),
        torch.quantile(distance.min(dim=0).values, 0.95),
    )


def training_loss(prediction, targets, config):
    logits = prediction["occupancy_logits"][0].float()
    occupied = targets["occupancy"]
    occupancy = balanced_occupancy_loss(logits, occupied)
    coarse = multiscale_occupancy_loss(
        logits, occupied, int(config["grid_resolution"])
    )
    xyz = F.smooth_l1_loss(prediction["xyz"][0, occupied].float(), targets["xyz"][occupied])
    scale = F.smooth_l1_loss(
        prediction["log_scale"][0, occupied].float(), targets["log_scale"][occupied]
    )
    opacity = F.l1_loss(
        prediction["opacity"][0, occupied].float(), targets["opacity"][occupied]
    )
    color = F.l1_loss(prediction["rgb"][0, occupied].float(), targets["rgb"][occupied])
    normal = 1.0 - torch.abs(
        (prediction["normal"][0, occupied].float() * targets["normal"][occupied]).sum(dim=1)
    ).mean()
    quaternion = 1.0 - torch.abs(
        (prediction["quaternion"][0, occupied].float() * targets["quaternion"][occupied]).sum(dim=1)
    ).mean()
    density = F.l1_loss(
        prediction["density"][0, occupied].float(), targets["density"][occupied]
    )
    loss = (
        float(config["occupancy_weight"]) * occupancy
        + float(config["coarse_occupancy_weight"]) * coarse
        + float(config["xyz_weight"]) * xyz
        + float(config["scale_weight"]) * scale
        + float(config["opacity_weight"]) * opacity
        + float(config["color_weight"]) * color
        + float(config["normal_weight"]) * normal
        + float(config["quaternion_weight"]) * quaternion
        + float(config["density_weight"]) * density
    )
    with torch.no_grad():
        chamfer, coverage = sampled_chamfer(prediction, targets)
        predicted_binary = logits > 0.0
        intersection = (predicted_binary & occupied).sum().float()
        union = (predicted_binary | occupied).sum().clamp_min(1).float()
    return loss, {
        "loss": float(loss.detach()),
        "occupancy_bce": float(occupancy.detach()),
        "coarse_occupancy_bce": float(coarse.detach()),
        "occupancy_iou": float(intersection / union),
        "xyz_l1": float(xyz.detach()),
        "scale_l1": float(scale.detach()),
        "opacity_l1": float(opacity.detach()),
        "color_l1": float(color.detach()),
        "normal_loss": float(normal.detach()),
        "quaternion_loss": float(quaternion.detach()),
        "density_l1": float(density.detach()),
        "chamfer": float(chamfer),
        "coverage_p95": float(coverage),
        "occupied_voxels": targets["occupied_count"],
        "predicted_occupied_voxels": int(predicted_binary.sum()),
    }


def aggregate(rows):
    if not rows:
        return {}
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def build_model(config, device):
    return TeacherSparseVoxelTransformer(
        point_feature_dim=13,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        grid_resolution=int(config["grid_resolution"]),
        grid_extent=float(config["grid_extent"]),
        heads=int(config["heads"]),
        latent_depth=int(config["latent_depth"]),
        decoder_depth=int(config["decoder_depth"]),
    ).to(device)


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    train_records = choose_records(protocol["train_scenes"], int(config["train_scenes"]))
    validation_records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    if args.smoke_only:
        train_records = train_records[:2]
        validation_records = validation_records[:1]
        config["steps"] = 2
    dataset = TeacherDataset(args.uco3d_root, train_records + validation_records)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = build_model(config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    trace = []
    start_step = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        trace = checkpoint.get("trace", [])
        start_step = int(checkpoint["step"])
    started = time.perf_counter(); skipped = 0
    steps = int(config["steps"])
    model.train()
    for step in range(start_step, steps):
        record = train_records[step % len(train_records)]
        teacher = prepare_teacher(
            dataset.load(record), int(config["teacher_points"]), device
        )
        if teacher is None:
            skipped += 1
            continue
        targets = voxel_targets(
            teacher, int(config["grid_resolution"]), float(config["grid_extent"])
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(teacher["features"][None])
        loss, metrics = training_loss(prediction, targets, config)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip"])
        )
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"non-finite gradient at step {step + 1}")
        optimizer.step()
        row = {
            "step": step + 1, "scene": record["sequence_name"],
            "grad_norm": float(grad_norm), **metrics,
        }
        trace.append(row)
        print(
            f"[train {step + 1}/{steps}] scene={row['scene']} loss={row['loss']:.4f} "
            f"iou={row['occupancy_iou']:.3f} chamfer={row['chamfer']:.4f} "
            f"p95={row['coverage_p95']:.4f} vox={row['predicted_occupied_voxels']}/"
            f"{row['occupied_voxels']} grad={row['grad_norm']:.2f}", flush=True,
        )
        if (step + 1) % int(config["checkpoint_every"]) == 0 or step + 1 == steps:
            torch.save({
                "step": step + 1, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(), "trace": trace, "config": config,
            }, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")

    model.eval(); validation_rows = []
    for index, record in enumerate(validation_records):
        teacher = prepare_teacher(
            dataset.load(record), int(config["teacher_points"]), device
        )
        if teacher is None:
            continue
        targets = voxel_targets(
            teacher, int(config["grid_resolution"]), float(config["grid_extent"])
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(teacher["features"][None])
        _, metrics = training_loss(prediction, targets, config)
        row = {"scene": record["sequence_name"], **metrics}
        validation_rows.append(row)
        print(
            f"[val {index + 1}/{len(validation_records)}] scene={row['scene']} "
            f"iou={row['occupancy_iou']:.3f} chamfer={row['chamfer']:.4f} "
            f"p95={row['coverage_p95']:.4f}", flush=True,
        )
    validation = {
        "protocol": "uco3d_teacher_sparse_voxel_local_anchor_v3",
        "test_split_accessed": False, "test_used_for_tuning": False,
        "rows": validation_rows, "aggregate": aggregate(validation_rows),
    }
    (args.output / "paired_validation.json").write_text(json.dumps(validation, indent=2) + "\n")
    summary = {
        "stage": "teacher_sparse_voxel_local_anchor_gate_v3",
        "completed": True, "steps": steps,
        "train_scenes": len(train_records), "validation_scenes": len(validation_rows),
        "parameter_count": parameter_count, "grid_resolution": int(config["grid_resolution"]),
        "voxel_query_count": int(config["grid_resolution"]) ** 3,
        "skipped_teacher_scenes": skipped,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "aggregate": validation["aggregate"], "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

