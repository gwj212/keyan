#!/usr/bin/env python3
"""Train a complete-object Teacher Gaussian patch autoencoder."""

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
from teacher_gaussian_patch_autoencoder import TeacherGaussianPatchAutoencoder
from train_teacher_visibility_completion import (
    canonical_cameras,
    image_dssim,
    stable_distance,
)
from uco3d import UCO3DDataset
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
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


def write_subset(path: Path, records: list[dict]) -> int:
    rows = []
    for record in records:
        frame = int(record["geometry_audit"]["selected_frame_numbers"][0])
        rows.append([record["sequence_name"], frame, "protocol://metadata"])
    path.write_text(json.dumps({"frozen_protocol": rows}, indent=2) + "\n")
    return len(rows)


def filter_official_foreground_records(
    root: Path,
    records: list[dict],
    minimum_count: int = 64,
) -> tuple[list[dict], list[dict]]:
    """Exclude scenes whose official Gaussian foreground mask is unusable.

    The object-only Teacher protocol must never infer a replacement mask from
    background Gaussians or another geometry source.  A scene is therefore
    excluded when the official ``fg_mask.npz`` is missing, unreadable, or has
    fewer than ``minimum_count`` foreground entries.  The returned audit rows
    make this data decision explicit and reproducible.
    """
    valid = []
    excluded = []
    for record in records:
        sequence_name = record["sequence_name"]
        relative = record.get("paths", {}).get("gaussian_splats")
        mask_path = root / relative / "fg_mask.npz" if relative else None
        count = 0
        reason = None
        if mask_path is None or not mask_path.is_file():
            reason = "missing_official_fg_mask"
        else:
            try:
                with np.load(mask_path) as payload:
                    if not payload.files:
                        reason = "empty_official_fg_mask_archive"
                    else:
                        count = int(np.asarray(payload[payload.files[0]], dtype=bool).sum())
            except Exception as error:  # Preserve the exact data failure in the audit.
                reason = f"unreadable_official_fg_mask:{type(error).__name__}"
        if reason is None and count < minimum_count:
            reason = "insufficient_official_foreground"
        if reason is None:
            valid.append(record)
        else:
            excluded.append({
                "sequence_name": sequence_name,
                "official_foreground_count": count,
                "minimum_required": int(minimum_count),
                "reason": reason,
                "mask_path": str(mask_path) if mask_path is not None else None,
            })
    return valid, excluded


class TeacherObjectDataset:
    def __init__(self, root: Path, records: list[dict], subset_file: Path):
        self.records = {record["sequence_name"]: record for record in records}
        builder = UCO3DFrameDataBuilder(
            dataset_root=str(root),
            load_images=False,
            load_depths=False,
            load_depth_masks=False,
            load_masks=False,
            load_gaussian_splats=True,
            gaussian_splats_truncate_background=True,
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
            subset_lists_file=str(subset_file),
            subsets=("frozen_protocol",),
            pick_sequences=tuple(self.records),
        )
        expected = {
            (record["sequence_name"], int(record["geometry_audit"]["selected_frame_numbers"][0]))
            for record in records
        }
        indexed = set(self.dataset._index.index.tolist())
        if expected != indexed:
            raise RuntimeError(
                f"protocol index mismatch missing={list(expected-indexed)[:5]} "
                f"extra={list(indexed-expected)[:5]}"
            )
        for key in sorted(expected):
            _ = self.dataset.meta[key]
        print(
            f"[data-audit] scenes={len(records)} exact_frames={len(expected)} "
            "missing=0 extra=0 metadata_load=passed",
            flush=True,
        )

    def load(self, record: dict):
        frame = int(record["geometry_audit"]["selected_frame_numbers"][0])
        return self.dataset[record["sequence_name"], frame].sequence_gaussian_splats


@torch.no_grad()
def prepare_object(splats, point_count: int):
    if splats is None or len(splats) < 64:
        return None
    opacity = torch.sigmoid(splats.opacities.flatten())
    active = torch.isfinite(splats.means).all(dim=1) & (opacity > 0.02)
    if getattr(splats, "fg_mask", None) is not None:
        active &= splats.fg_mask.bool()
    indices = torch.nonzero(active, as_tuple=False)[:, 0]
    if indices.numel() < 64:
        return None
    selected = deterministic_spatial_sample(splats.means, indices, point_count)
    if selected.numel() < point_count:
        repeats = (point_count + selected.numel() - 1) // selected.numel()
        selected = selected.repeat(repeats)[:point_count]
    xyz_world = splats.means[selected].float()
    center = xyz_world.median(dim=0).values
    radius = torch.quantile(
        torch.linalg.vector_norm(xyz_world - center, dim=1), 0.95
    ).clamp_min(1e-4)
    xyz = ((xyz_world - center) / radius).clamp(-1.6, 1.6)
    log_scale = (splats.scales[selected].float() - torch.log(radius)).clamp(-10, 1)
    opacity = torch.sigmoid(splats.opacities[selected].float()).reshape(-1, 1)
    rgb = (0.5 + SH0 * splats.sh0[selected].float()).clamp(0, 1)
    quaternion = F.normalize(splats.quats[selected].float(), dim=-1, eps=1e-6)
    return torch.cat((xyz, log_scale, opacity, rgb, quaternion), dim=1)


def sampled_indices(length: int, count: int, device):
    return torch.linspace(0, length - 1, min(length, count), device=device).round().long()


def canonical_render(prediction, target, config):
    from gsplat import rasterization

    size = int(config["render_size"])
    viewmats = canonical_cameras(target.device, int(config["render_views"]))
    focal = 0.8 * size
    intrinsics = target.new_tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]]
    )[None].repeat(len(viewmats), 1, 1)
    with torch.no_grad():
        target_rgb, target_alpha, _ = rasterization(
            means=target[:, :3].float(),
            quats=target[:, 10:14].float(),
            scales=torch.exp(target[:, 3:6].float()).clamp(1e-5, 2.0),
            opacities=target[:, 6].float().clamp(1e-5, 1 - 1e-5),
            colors=target[:, 7:10].float(),
            viewmats=viewmats,
            Ks=intrinsics,
            width=size,
            height=size,
            sh_degree=None,
            near_plane=0.01,
            far_plane=20.0,
        )
    predicted_rgb, predicted_alpha, _ = rasterization(
        means=prediction["xyz"][0].float().detach(),
        quats=prediction["quaternion"][0].float().detach(),
        scales=torch.exp(prediction["log_scale"][0].float().detach()).clamp(1e-5, 2.0),
        opacities=prediction["opacity"][0, :, 0].float().clamp(1e-5, 1 - 1e-5),
        colors=prediction["rgb"][0].float(),
        viewmats=viewmats,
        Ks=intrinsics,
        width=size,
        height=size,
        sh_degree=None,
        near_plane=0.01,
        far_plane=20.0,
    )
    rgb = F.l1_loss(predicted_rgb[..., :3], target_rgb[..., :3])
    alpha = F.l1_loss(predicted_alpha, target_alpha)
    dssim = image_dssim(predicted_rgb[..., :3], target_rgb[..., :3])
    return rgb, alpha, dssim


def reconstruction_loss(prediction, target, config, render=False):
    batch_rows = []
    losses = []
    for batch_index in range(target.shape[0]):
        pred_full = prediction["xyz"][batch_index].float()
        truth_full = target[batch_index].float()
        pred_pick = sampled_indices(len(pred_full), int(config["match_pred_points"]), pred_full.device)
        truth_pick = sampled_indices(len(truth_full), int(config["match_target_points"]), truth_full.device)
        pred_xyz = pred_full[pred_pick]
        truth = truth_full[truth_pick]
        truth_xyz = truth[:, :3]
        with torch.no_grad():
            distance = stable_distance(pred_xyz, truth_xyz)
            pred_nearest, pred_match = distance.min(dim=1)
            truth_nearest, truth_match = distance.min(dim=0)
        forward = F.smooth_l1_loss(pred_xyz, truth_xyz[pred_match], reduction="none").mean(dim=1)
        backward = F.smooth_l1_loss(pred_xyz[truth_match], truth_xyz, reduction="none").mean(dim=1)
        geometry = forward.mean() + backward.mean()
        matched = truth[pred_match]
        scale = F.smooth_l1_loss(
            prediction["log_scale"][batch_index, pred_pick].float(), matched[:, 3:6]
        )
        opacity = F.l1_loss(
            prediction["opacity"][batch_index, pred_pick].float(), matched[:, 6:7]
        )
        color = F.l1_loss(
            prediction["rgb"][batch_index, pred_pick].float(), matched[:, 7:10]
        )
        quaternion = 1.0 - torch.abs(
            (
                prediction["quaternion"][batch_index, pred_pick].float()
                * matched[:, 10:14]
            ).sum(dim=1)
        ).mean()
        centers = prediction["patch_centers"][batch_index].float()
        with torch.no_grad():
            center_distance = stable_distance(centers, truth_xyz)
            center_nearest = center_distance.min(dim=1).values
            pair = stable_distance(centers, centers)
            pair = pair + torch.eye(len(centers), device=centers.device) * 10.0
            center_spacing = pair.min(dim=1).values
        center_surface = F.smooth_l1_loss(
            centers,
            truth_xyz[center_distance.argmin(dim=1)],
        )
        repulsion = F.relu(
            float(config["patch_repulsion_distance"]) - center_spacing
        ).mean()
        loss = (
            float(config["geometry_weight"]) * geometry
            + float(config["scale_weight"]) * scale
            + float(config["opacity_weight"]) * opacity
            + float(config["color_weight"]) * color
            + float(config["quaternion_weight"]) * quaternion
            + float(config["patch_surface_weight"]) * center_surface
            + float(config["patch_repulsion_weight"]) * repulsion
        )
        losses.append(loss)
        batch_rows.append(
            {
                "chamfer": float((pred_nearest.mean() + truth_nearest.mean()).detach()),
                "precision_p95": float(torch.quantile(pred_nearest, 0.95).detach()),
                "coverage_p95": float(torch.quantile(truth_nearest, 0.95).detach()),
                "scale_l1": float(scale.detach()),
                "opacity_l1": float(opacity.detach()),
                "color_l1": float(color.detach()),
                "quaternion_loss": float(quaternion.detach()),
                "patch_surface": float(center_nearest.mean().detach()),
                "patch_repulsion": float(repulsion.detach()),
            }
        )
    total = torch.stack(losses).mean()
    render_values = [total * 0.0] * 3
    if render:
        render_values = canonical_render(
            {key: value[:1] for key, value in prediction.items()}, target[0], config
        )
        total = (
            total
            + float(config["render_rgb_weight"]) * render_values[0]
            + float(config["render_alpha_weight"]) * render_values[1]
            + float(config["render_dssim_weight"]) * render_values[2]
        )
    metrics = {
        key: float(np.mean([row[key] for row in batch_rows]))
        for key in batch_rows[0]
    }
    metrics.update(
        {
            "loss": float(total.detach()),
            "render_rgb": float(render_values[0].detach()),
            "render_alpha": float(render_values[1].detach()),
            "render_dssim": float(render_values[2].detach()),
        }
    )
    return total, metrics


def aggregate(rows):
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def save_checkpoint(path, model, optimizer, scheduler, step, trace, config, best_score, bad):
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "trace": trace,
            "config": config,
            "best_score": best_score,
            "bad_validations": bad,
        },
        path,
    )


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    requested_train = int(config["train_scenes"])
    requested_validation = int(config["validation_scenes"])
    # Some official sequences contain too few active foreground Teacher splats
    # to define a meaningful complete-object target.  Draw a deterministic
    # surplus from each already-frozen split and backfill within that split;
    # never substitute train scenes for validation scenes or vice versa.
    train_records = list(protocol["train_scenes"][: requested_train + 50])
    validation_records = list(
        protocol["validation_scenes"][: requested_validation + 20]
    )
    if args.smoke_only:
        train_records = train_records[:4]
        validation_records = validation_records[:2]
        requested_train = 4
        requested_validation = 2
        config["maximum_steps"] = 2
        config["minimum_steps"] = 0
        config["validation_every"] = 1
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    subset_file = args.output / "frozen_protocol_subset_lists.json"
    write_subset(subset_file, train_records + validation_records)
    dataset = TeacherObjectDataset(
        args.uco3d_root, train_records + validation_records, subset_file
    )
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    device = torch.device("cuda:0")
    model = TeacherGaussianPatchAutoencoder(
        point_dim=14,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        patch_count=int(config["patch_count"]),
        slots_per_patch=int(config["slots_per_patch"]),
        heads=int(config["heads"]),
        encoder_depth=int(config["encoder_depth"]),
        decoder_depth=int(config["decoder_depth"]),
        extent=float(config["extent"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
        amsgrad=True,
    )
    maximum_steps = int(config["maximum_steps"])
    warmup = int(config["warmup_steps"])
    minimum_ratio = float(config["minimum_learning_rate"]) / float(config["learning_rate"])

    def lr_factor(step):
        if step < warmup:
            return max(1e-3, float(step + 1) / max(1, warmup))
        progress = min(1.0, (step - warmup) / max(1, maximum_steps - warmup))
        return minimum_ratio + (1.0 - minimum_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    trace = []
    start_step = 0
    best_score = float("inf")
    best_geometry = float("inf")
    best_render = float("inf")
    bad_validations = 0
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        trace = checkpoint.get("trace", [])
        start_step = int(checkpoint["step"])
        best_score = float(checkpoint.get("best_score", best_score))
        bad_validations = int(checkpoint.get("bad_validations", 0))
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    prepared_cache = {}

    # Loading compressed uCO3D splats from SQLite/archives inside every
    # optimizer step leaves the GPU idle.  The normalized foreground tensors
    # are small (~150 MiB for this 330-scene gate), so prepare every frozen
    # protocol scene once and retain only the compact tensors in pinned memory.
    cache_started = time.perf_counter()
    all_records = train_records + validation_records
    for cache_index, record in enumerate(all_records):
        key = record["sequence_name"]
        value = prepare_object(dataset.load(record), int(config["point_count"]))
        if value is not None:
            prepared_cache[key] = value.pin_memory()
        if (cache_index + 1) % 25 == 0 or cache_index + 1 == len(all_records):
            print(
                f"[cache {cache_index+1}/{len(all_records)}] "
                f"valid={len(prepared_cache)} elapsed={time.perf_counter()-cache_started:.1f}s",
                flush=True,
            )
    rejected_prepared = [
        record["sequence_name"]
        for record in all_records
        if record["sequence_name"] not in prepared_cache
    ]
    train_records = [
        record for record in train_records
        if record["sequence_name"] in prepared_cache
    ][:requested_train]
    validation_records = [
        record for record in validation_records
        if record["sequence_name"] in prepared_cache
    ][:requested_validation]
    if len(train_records) != requested_train or len(validation_records) != requested_validation:
        raise RuntimeError(
            "insufficient valid Teacher scenes after deterministic backfill: "
            f"train={len(train_records)}/{requested_train} "
            f"validation={len(validation_records)}/{requested_validation}"
        )
    (args.output / "selected_protocol_records.json").write_text(
        json.dumps(
            {
                "train": [record["sequence_name"] for record in train_records],
                "validation": [record["sequence_name"] for record in validation_records],
                "rejected_too_few_active_foreground_splats": rejected_prepared,
                "test_split_accessed": False,
            },
            indent=2,
        ) + "\n"
    )
    print(
        f"[cache-selection] train={len(train_records)} "
        f"validation={len(validation_records)} rejected={len(rejected_prepared)}",
        flush=True,
    )

    def load_prepared(record):
        key = record["sequence_name"]
        return prepared_cache.get(key)

    def validate(step):
        model.eval()
        rows = []
        with torch.no_grad():
            for index, record in enumerate(validation_records):
                target = load_prepared(record)
                if target is None:
                    continue
                target = target[None].to(device, non_blocking=True)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    prediction = model(target)
                    _, metrics = reconstruction_loss(
                        prediction, target, config, render=True
                    )
                row = {"step": step, "scene": record["sequence_name"], **metrics}
                rows.append(row)
                print(
                    f"[val {index+1}/{len(validation_records)}] scene={row['scene']} "
                    f"ch={row['chamfer']:.4f} cov={row['coverage_p95']:.4f} "
                    f"rgb={row['render_rgb']:.4f} alpha={row['render_alpha']:.4f}",
                    flush=True,
                )
        result = aggregate(rows)
        score = (
            result["chamfer"]
            + 1.5 * result["coverage_p95"]
            + 0.5 * result["precision_p95"]
            + float(config["validation_render_weight"])
            * (result["render_rgb"] + result["render_alpha"] + result["render_dssim"])
        )
        model.train()
        return rows, result, score

    started = time.perf_counter()
    model.train()
    batch_size = int(config["batch_size"])
    render_every = int(config["render_every"])
    stopped_early = False
    for step in range(start_step, maximum_steps):
        samples = []
        absolute_start = step * batch_size
        epoch = absolute_start // len(train_records)
        order = list(range(len(train_records)))
        random.Random(seed + epoch).shuffle(order)
        for offset in range(batch_size):
            absolute = absolute_start + offset
            sample_epoch = absolute // len(train_records)
            if sample_epoch != epoch:
                epoch = sample_epoch
                order = list(range(len(train_records)))
                random.Random(seed + epoch).shuffle(order)
            record = train_records[order[absolute % len(train_records)]]
            prepared = load_prepared(record)
            if prepared is not None:
                samples.append(prepared)
        if not samples:
            continue
        target = torch.stack(samples).to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(target)
            loss, metrics = reconstruction_loss(
                prediction,
                target,
                config,
                render=((step + 1) % render_every == 0),
            )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step+1}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        if not torch.isfinite(grad):
            raise FloatingPointError(f"non-finite gradient at step {step+1}")
        optimizer.step(); scheduler.step()
        row = {
            "step": step + 1,
            "batch_size": len(samples),
            "grad_norm": float(grad),
            "lr": float(optimizer.param_groups[0]["lr"]),
            **metrics,
        }
        trace.append(row)
        print(
            f"[train {step+1}/{maximum_steps}] loss={row['loss']:.4f} "
            f"ch={row['chamfer']:.4f} cov={row['coverage_p95']:.4f} "
            f"rgb={row['render_rgb']:.4f} alpha={row['render_alpha']:.4f} "
            f"grad={row['grad_norm']:.2f}",
            flush=True,
        )
        if (step + 1) % int(config["checkpoint_every"]) == 0:
            save_checkpoint(
                args.output / "last.pt", model, optimizer, scheduler,
                step + 1, trace, config, best_score, bad_validations,
            )
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        if (step + 1) % int(config["validation_every"]) == 0 or step + 1 == maximum_steps:
            rows, result, score = validate(step + 1)
            payload = {"step": step + 1, "score": score, "aggregate": result, "rows": rows, "test_split_accessed": False}
            (args.output / "validation_latest.json").write_text(json.dumps(payload, indent=2) + "\n")
            improved = score < best_score - float(config["early_stop_min_delta"])
            if improved:
                best_score = score
                bad_validations = 0
                save_checkpoint(
                    args.output / "best_composite.pt", model, optimizer, scheduler,
                    step + 1, trace, config, best_score, bad_validations,
                )
            else:
                bad_validations += 1
            if result["chamfer"] < best_geometry:
                best_geometry = result["chamfer"]
                save_checkpoint(
                    args.output / "best_geometry.pt", model, optimizer, scheduler,
                    step + 1, trace, config, best_score, bad_validations,
                )
            render_score = result["render_rgb"] + result["render_alpha"] + result["render_dssim"]
            if render_score < best_render:
                best_render = render_score
                save_checkpoint(
                    args.output / "best_render.pt", model, optimizer, scheduler,
                    step + 1, trace, config, best_score, bad_validations,
                )
            print(
                f"[validation-summary] step={step+1} score={score:.5f} "
                f"best={best_score:.5f} bad={bad_validations}/{config['early_stop_patience']}",
                flush=True,
            )
            if (
                step + 1 >= int(config["minimum_steps"])
                and bad_validations >= int(config["early_stop_patience"])
            ):
                stopped_early = True
                break
    final_step = trace[-1]["step"] if trace else start_step
    rows, result, final_score = validate(final_step)
    save_checkpoint(
        args.output / "last.pt", model, optimizer, scheduler,
        final_step, trace, config, best_score, bad_validations,
    )
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    (args.output / "paired_validation.json").write_text(
        json.dumps(
            {
                "protocol": "complete foreground Teacher autoencoding",
                "rows": rows,
                "aggregate": result,
                "test_split_accessed": False,
                "test_used_for_tuning": False,
            },
            indent=2,
        ) + "\n"
    )
    summary = {
        "stage": config["stage_name"],
        "completed": True,
        "stopped_early": stopped_early,
        "steps": final_step,
        "maximum_steps": maximum_steps,
        "train_scenes": len(train_records),
        "validation_scenes": len(validation_records),
        "parameter_count": parameter_count,
        "output_gaussians": model.output_count,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "elapsed_seconds": time.perf_counter() - started,
        "best_score": best_score,
        "final_score": final_score,
        "aggregate": result,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
