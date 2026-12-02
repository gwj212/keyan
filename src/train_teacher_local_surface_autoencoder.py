#!/usr/bin/env python3
"""Train the grouped local-surface Teacher Gaussian autoencoder."""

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

from audit_teacher_local_token_oracle import farthest_points, local_farthest
from teacher_local_surface_autoencoder import TeacherLocalSurfaceAutoencoder
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from train_teacher_visibility_completion import canonical_cameras, stable_distance
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


@torch.no_grad()
def build_groups(target: torch.Tensor, groups: int, slots: int):
    xyz = target[:, :3]
    center_indices = farthest_points(xyz, groups)
    centers = xyz[center_indices]
    assignment = stable_distance(xyz, centers).argmin(dim=1)
    rows = []
    for group in range(groups):
        members = torch.nonzero(assignment == group, as_tuple=False)[:, 0]
        if members.numel() == 0:
            members = center_indices[group : group + 1]
        chosen = local_farthest(xyz[members], slots)
        rows.append(members[chosen])
    grouped = target[torch.stack(rows)]
    distance = torch.linalg.vector_norm(grouped[..., :3] - centers[:, None], dim=-1)
    radii = torch.quantile(distance, 0.90, dim=1, keepdim=True).clamp(0.015, 0.45)
    local_xyz = (grouped[..., :3] - centers[:, None]) / radii[:, :, None]
    local_features = torch.cat((local_xyz, grouped[..., 3:]), dim=-1)
    return {
        "local_features": local_features.cpu().pin_memory(),
        "centers": centers.cpu().pin_memory(),
        "radii": radii.cpu().pin_memory(),
        "target_grouped": grouped.cpu().pin_memory(),
        "target_full": target.cpu().pin_memory(),
    }


def sinkhorn_plan(cost: torch.Tensor, epsilon: float, iterations: int):
    log_plan = -cost / float(epsilon)
    for _ in range(int(iterations)):
        log_plan = log_plan - torch.logsumexp(log_plan, dim=-1, keepdim=True)
        log_plan = log_plan - torch.logsumexp(log_plan, dim=-2, keepdim=True)
    return torch.exp(log_plan)


def local_reconstruction_loss(prediction, target, config):
    pred_xyz = prediction["xyz_grouped"].float()
    target_xyz = target[..., :3].float()
    cost = (pred_xyz[:, :, :, None] - target_xyz[:, :, None]).square().sum(dim=-1)
    plan = sinkhorn_plan(cost, config["sinkhorn_epsilon"], config["sinkhorn_iterations"])
    normalizer = pred_xyz.shape[0] * pred_xyz.shape[1] * pred_xyz.shape[2]
    geometry = (plan * cost).sum() / normalizer

    def pair_l1(predicted, truth):
        pair = (predicted[:, :, :, None] - truth[:, :, None]).abs().mean(dim=-1)
        return (plan * pair).sum() / normalizer

    scale = pair_l1(prediction["log_scale_grouped"].float(), target[..., 3:6].float())
    opacity = pair_l1(prediction["opacity_grouped"].float(), target[..., 6:7].float())
    color = pair_l1(prediction["rgb_grouped"].float(), target[..., 7:10].float())
    pred_q = prediction["quaternion_grouped"].float()
    target_q = target[..., 10:14].float()
    quaternion_pair = 1.0 - torch.abs(
        (pred_q[:, :, :, None] * target_q[:, :, None]).sum(dim=-1)
    )
    quaternion = (plan * quaternion_pair).sum() / normalizer

    with torch.no_grad():
        distance = torch.sqrt(cost.clamp_min(0) + 1e-8)
        precision = distance.min(dim=-1).values
        coverage = distance.min(dim=-2).values
    loss = (
        float(config["geometry_weight"]) * geometry
        + float(config["scale_weight"]) * scale
        + float(config["opacity_weight"]) * opacity
        + float(config["color_weight"]) * color
        + float(config["quaternion_weight"]) * quaternion
    )
    return loss, {
        "local_ot": float(geometry.detach()),
        "precision_p95": float(torch.quantile(precision, 0.95)),
        "coverage_p95": float(torch.quantile(coverage, 0.95)),
        "scale_l1": float(scale.detach()),
        "opacity_l1": float(opacity.detach()),
        "color_l1": float(color.detach()),
        "quaternion_loss": float(quaternion.detach()),
    }


def rasterize(prediction, target, size: int):
    from gsplat import rasterization

    device = prediction["xyz"].device
    viewmats = canonical_cameras(device, 6).float()
    focal = 0.8 * size
    intrinsics = torch.tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]],
        device=device, dtype=torch.float32,
    )[None].repeat(len(viewmats), 1, 1)

    def run(means, quats, log_scale, opacity, rgb):
        rendered, alpha, _ = rasterization(
            means=means.float(),
            quats=quats.float(),
            scales=torch.exp(log_scale.float()).clamp(2e-5, 0.35),
            opacities=opacity.float().flatten().clamp(1e-4, 1 - 1e-4),
            colors=rgb.float(),
            viewmats=viewmats,
            Ks=intrinsics,
            width=size,
            height=size,
            sh_degree=None,
            near_plane=0.01,
            far_plane=20.0,
        )
        rendered = rendered[..., :3]
        alpha = alpha[..., :1]
        return rendered + (1 - alpha), alpha

    predicted = run(
        prediction["xyz"][0], prediction["quaternion"][0],
        prediction["log_scale"][0], prediction["opacity"][0], prediction["rgb"][0],
    )
    with torch.no_grad():
        teacher = run(
            target[:, :3], target[:, 10:14], target[:, 3:6],
            target[:, 6:7], target[:, 7:10],
        )
    return teacher, predicted


def render_loss(prediction, target, config):
    (target_rgb, target_alpha), (pred_rgb, pred_alpha) = rasterize(
        prediction, target, int(config["render_size"])
    )
    support = ((target_alpha.detach() > 0.01) | (pred_alpha.detach() > 0.01)).float()
    support_count = support.sum().clamp_min(1)
    alpha_l1 = ((target_alpha - pred_alpha).abs() * support).sum() / support_count
    intersection = (target_alpha * pred_alpha).sum()
    alpha_dice = 1.0 - (2 * intersection + 1e-5) / (
        target_alpha.sum() + pred_alpha.sum() + 1e-5
    )
    rgb_weight = target_alpha.detach()
    rgb = ((target_rgb - pred_rgb).abs() * rgb_weight).sum() / (
        3 * rgb_weight.sum().clamp_min(1e-5)
    )
    area = torch.abs(torch.log((pred_alpha.sum() + 1e-5) / (target_alpha.sum() + 1e-5)))
    loss = (
        float(config["render_rgb_weight"]) * rgb
        + float(config["render_alpha_weight"]) * alpha_l1
        + float(config["render_dice_weight"]) * alpha_dice
        + float(config["render_area_weight"]) * area
    )
    with torch.no_grad():
        target_mask = target_alpha[..., 0] > 0.10
        pred_mask = pred_alpha[..., 0] > 0.10
        hard_iou = (target_mask & pred_mask).sum() / (target_mask | pred_mask).sum().clamp_min(1)
        soft_iou = torch.minimum(target_alpha, pred_alpha).sum() / torch.maximum(
            target_alpha, pred_alpha
        ).sum().clamp_min(1e-6)
    return loss, {
        "render_rgb_object": float(rgb.detach()),
        "render_alpha_support_l1": float(alpha_l1.detach()),
        "render_alpha_dice_loss": float(alpha_dice.detach()),
        "render_area_log_error": float(area.detach()),
        "silhouette_iou_010": float(hard_iou),
        "soft_alpha_iou": float(soft_iou),
    }


def aggregate(rows):
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def save_checkpoint(path, model, optimizer, scheduler, step, trace, config, best, bad):
    torch.save({
        "step": step,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "trace": trace,
        "config": config,
        "best_score": best,
        "bad_validations": bad,
    }, path)


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_train = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    by_validation = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = [by_train[name] for name in selected["train"]]
    validation_records = [by_validation[name] for name in selected["validation"]]
    if args.smoke_only:
        train_records = train_records[:4]
        validation_records = validation_records[:2]
        config["maximum_steps"] = 2
        config["minimum_steps"] = 0
        config["validation_every"] = 1
        config["render_every"] = 1
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    dataset = TeacherObjectDataset(
        args.uco3d_root,
        train_records + validation_records,
        args.selection_run_dir / "frozen_protocol_subset_lists.json",
    )
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda:0")
    groups = int(config["groups"]); slots = int(config["slots_per_group"])

    cache = {}
    cache_started = time.perf_counter()
    for index, record in enumerate(train_records + validation_records):
        target = prepare_object(dataset.load(record), groups * slots)
        if target is None:
            raise RuntimeError(f"selected scene became invalid: {record['sequence_name']}")
        cache[record["sequence_name"]] = build_groups(target.to(device), groups, slots)
        if (index + 1) % 10 == 0 or index + 1 == len(train_records) + len(validation_records):
            print(
                f"[cache {index+1}/{len(train_records)+len(validation_records)}] "
                f"elapsed={time.perf_counter()-cache_started:.1f}s", flush=True,
            )

    model = TeacherLocalSurfaceAutoencoder(
        point_dim=14,
        model_dim=int(config["model_dim"]),
        slots_per_group=slots,
        heads=int(config["heads"]),
        depth=int(config["depth"]),
        architecture_version=config.get("architecture_version", "v2"),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), amsgrad=True,
    )
    maximum_steps = int(config["maximum_steps"])
    warmup = int(config["warmup_steps"])
    minimum_ratio = float(config["minimum_learning_rate"]) / float(config["learning_rate"])

    def lr_factor(step):
        if step < warmup:
            return max(1e-3, (step + 1) / max(1, warmup))
        progress = min(1.0, (step - warmup) / max(1, maximum_steps - warmup))
        return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    trace = []; best = float("inf"); bad = 0; stopped_early = False
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    def batch(records, indices):
        items = [cache[records[index]["sequence_name"]] for index in indices]
        return {
            key: torch.stack([item[key] for item in items]).to(device, non_blocking=True)
            for key in items[0]
        }

    @torch.no_grad()
    def validate(step):
        model.eval(); rows = []
        for index, record in enumerate(validation_records):
            item = batch(validation_records, [index])
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = model(item["local_features"], item["centers"], item["radii"])
                local_loss, metrics = local_reconstruction_loss(
                    prediction, item["target_grouped"], config
                )
            _, render_metrics = render_loss(prediction, item["target_full"][0], config)
            row = {"step": step, "scene": record["sequence_name"], **metrics, **render_metrics}
            rows.append(row)
            print(
                f"[val {index+1}/{len(validation_records)}] {row['scene']} "
                f"ot={row['local_ot']:.4f} iou={row['silhouette_iou_010']:.3f} "
                f"soft={row['soft_alpha_iou']:.3f}", flush=True,
            )
        result = aggregate(rows)
        score = (
            result["local_ot"] + 0.5 * result["coverage_p95"]
            + (1 - result["silhouette_iou_010"])
            + (1 - result["soft_alpha_iou"])
            + float(config.get("selection_scale_weight", 0.0)) * result["scale_l1"]
            + float(config.get("selection_opacity_weight", 0.0)) * result["opacity_l1"]
            + float(config.get("selection_color_weight", 0.0)) * result["color_l1"]
            + float(config.get("selection_quaternion_weight", 0.0)) * result["quaternion_loss"]
            + float(config.get("selection_render_rgb_weight", 0.0)) * result["render_rgb_object"]
        )
        model.train()
        return rows, result, score

    started = time.perf_counter(); model.train()
    batch_size = int(config["batch_size"])
    for step in range(maximum_steps):
        epoch = (step * batch_size) // len(train_records)
        order = list(range(len(train_records)))
        random.Random(seed + epoch).shuffle(order)
        indices = [order[(step * batch_size + offset) % len(train_records)] for offset in range(batch_size)]
        item = batch(train_records, indices)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(item["local_features"], item["centers"], item["radii"])
            loss, metrics = local_reconstruction_loss(prediction, item["target_grouped"], config)
        render_metrics = {
            "render_rgb_object": 0.0, "render_alpha_support_l1": 0.0,
            "render_alpha_dice_loss": 0.0, "render_area_log_error": 0.0,
            "silhouette_iou_010": 0.0, "soft_alpha_iou": 0.0,
        }
        if (step + 1) % int(config["render_every"]) == 0:
            with torch.autocast(device_type="cuda", enabled=False):
                image_loss, render_metrics = render_loss(
                    {key: value[:1] for key, value in prediction.items()},
                    item["target_full"][0], config,
                )
            loss = loss + image_loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step+1}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        if not torch.isfinite(grad):
            raise FloatingPointError(f"non-finite gradient at step {step+1}")
        optimizer.step(); scheduler.step()
        row = {
            "step": step + 1, "loss": float(loss.detach()), "grad_norm": float(grad),
            "lr": float(optimizer.param_groups[0]["lr"]), **metrics, **render_metrics,
        }
        trace.append(row)
        print(
            f"[train {step+1}/{maximum_steps}] loss={row['loss']:.4f} "
            f"ot={row['local_ot']:.4f} cov={row['coverage_p95']:.4f} "
            f"iou={row['silhouette_iou_010']:.3f} grad={row['grad_norm']:.2f}", flush=True,
        )
        if (step + 1) % int(config["checkpoint_every"]) == 0:
            save_checkpoint(args.output / "last.pt", model, optimizer, scheduler, step + 1, trace, config, best, bad)
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        if (step + 1) % int(config["validation_every"]) == 0 or step + 1 == maximum_steps:
            rows, result, score = validate(step + 1)
            payload = {"step": step + 1, "score": score, "aggregate": result, "rows": rows, "test_split_accessed": False}
            (args.output / "validation_latest.json").write_text(json.dumps(payload, indent=2) + "\n")
            if score < best - float(config["early_stop_min_delta"]):
                best = score; bad = 0
                save_checkpoint(args.output / "best.pt", model, optimizer, scheduler, step + 1, trace, config, best, bad)
            else:
                bad += 1
            print(
                f"[validation-summary] step={step+1} score={score:.5f} "
                f"best={best:.5f} bad={bad}/{config['early_stop_patience']} "
                f"iou={result['silhouette_iou_010']:.3f} soft={result['soft_alpha_iou']:.3f}",
                flush=True,
            )
            if step + 1 >= int(config["minimum_steps"]) and bad >= int(config["early_stop_patience"]):
                stopped_early = True
                break

    final_step = trace[-1]["step"]
    rows, result, final_score = validate(final_step)
    save_checkpoint(args.output / "last.pt", model, optimizer, scheduler, final_step, trace, config, best, bad)
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    (args.output / "paired_validation.json").write_text(json.dumps({
        "rows": rows, "aggregate": result, "test_split_accessed": False,
        "test_used_for_tuning": False,
    }, indent=2) + "\n")
    summary = {
        "stage": config["stage_name"], "completed": True,
        "stopped_early": stopped_early, "steps": final_step,
        "train_scenes": len(train_records), "validation_scenes": len(validation_records),
        "parameter_count": parameter_count, "groups": groups, "slots_per_group": slots,
        "output_gaussians": groups * slots,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "elapsed_seconds": time.perf_counter() - started,
        "best_score": best, "final_score": final_score, "aggregate": result,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
