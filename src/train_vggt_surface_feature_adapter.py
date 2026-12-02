#!/usr/bin/env python3
"""Train the VGGT->v11 surface feature bridge on train/internal data only.

The VGGT reconstruction and the 37M-parameter v11 surface-split prior remain
frozen.  Only a small identity-initialized feature adapter is optimized.  This
is the recovery experiment for the v13 regression: it preserves v11's
continuous Gaussian split tree while teaching it to consume VGGT-visible
Gaussians instead of Teacher-visible Gaussians.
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
sys.path[:0] = [
    str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from completion_head import predicted_foreground_probability
from surface_split_vggt_adapter import (
    SurfaceFeatureAdapter,
    canonical_visible_features,
    load_surface_split_model,
    transform_gaussians_similarity,
)
from teacher_3d_complement import deterministic_spatial_sample
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_geodiff_vggt_stage1 import scene_gaussians
from train_joint_gaussian_set_rectangular import choose_records
from train_teacher_hierarchical_surface_autoencoder import (
    dense_surface_losses,
    projected_center_visibility,
    quaternion_to_matrix,
)
from train_unified_teacher_gaussian import proportional_hw
from train_visibility_complement_field import load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol

SH0 = 0.28209479177387814


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--surface-checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-scenes", type=int, default=40)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--checkpoint-every", type=int, default=100)
    parser.add_argument("--smoke-steps", type=int, default=0)
    parser.add_argument("--adapter-warm-start", type=Path)
    parser.add_argument("--tune-surface-head", action="store_true")
    parser.add_argument("--surface-learning-rate", type=float, default=2e-5)
    return parser.parse_args()


def sampled_indices(xyz, indices, count):
    selected = deterministic_spatial_sample(xyz, indices, min(count, int(indices.numel())))
    if selected.numel() < count:
        repeats = (count + selected.numel() - 1) // selected.numel()
        selected = selected.repeat(repeats)[:count]
    return selected


@torch.no_grad()
def teacher_features(splats, indices, frame, count, device):
    selected = sampled_indices(splats.means, indices.cpu(), count)
    xyz = ((splats.means[selected].float().to(device) - frame.centre) / frame.radius).clamp(-1.5, 1.5)
    log_scale = (
        splats.scales[selected].float().to(device) - torch.log(frame.radius)
    ).clamp(-9.0, 1.0)
    opacity = torch.sigmoid(splats.opacities[selected].float().to(device)).reshape(-1, 1)
    rgb = (0.5 + SH0 * splats.sh0[selected].float().to(device)).clamp(0.0, 1.0)
    quaternion = F.normalize(splats.quats[selected].float().to(device), dim=-1, eps=1e-8)
    rotation = quaternion_to_matrix(quaternion)
    minimum_axis = torch.argmin(log_scale, dim=1)
    normal = rotation[torch.arange(len(rotation), device=device), :, minimum_axis]
    normal = F.normalize(normal, dim=-1, eps=1e-8)
    features = torch.cat((xyz, log_scale, opacity, rgb, normal), dim=-1)
    return features, quaternion


def latent_loss(predicted, target):
    rows = []
    for branch in ("geometry", "appearance"):
        left = F.normalize(predicted[branch].float(), dim=-1, eps=1e-8)
        right = F.normalize(target[branch].float(), dim=-1, eps=1e-8)
        rows.append((1.0 - (left * right).sum(-1)).mean())
        rows.append(0.25 * F.smooth_l1_loss(predicted[branch].float(), target[branch].float()))
    return torch.stack(rows).sum()


def save_checkpoint(path, step, adapter, surface_model, optimizer, trace, metadata):
    surface_head = {
        name: value.detach().cpu()
        for name, value in surface_model.state_dict().items()
        if any(
            name.startswith(prefix)
            for prefix in (
                "surface_", "split_", "dense_count_head", "dense_presence_head"
            )
        )
    }
    torch.save({
        "step": int(step),
        "adapter": adapter.state_dict(),
        "surface_head": surface_head,
        "optimizer": optimizer.state_dict(),
        "trace": trace,
        "metadata": metadata,
    }, path)


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    records = choose_records(protocol["train_scenes"], args.train_scenes)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n")

    random.seed(20261125)
    np.random.seed(20261125)
    torch.manual_seed(20261125)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a, initial_field=args.initial_field,
        resume_checkpoint=None, initial_object_head=PROJECT / "outputs/unused.pt",
    )
    vggt, _, warm_start = load_model_and_field(model_args, config, device)
    surface_model, surface_config = load_surface_split_model(args.surface_checkpoint, device)
    surface_model.requires_grad_(False).eval()
    adapter = SurfaceFeatureAdapter().to(device)
    if args.adapter_warm_start is not None:
        warm = torch.load(args.adapter_warm_start, map_location="cpu")
        adapter.load_state_dict(warm["adapter"])
        if "surface_head" in warm:
            surface_model.load_state_dict(warm["surface_head"], strict=False)
    parameter_groups = [{"params": list(adapter.parameters()), "lr": args.learning_rate}]
    surface_trainable = []
    if args.tune_surface_head:
        for name, parameter in surface_model.named_parameters():
            if any(
                name.startswith(prefix)
                for prefix in (
                    "surface_", "split_", "dense_count_head", "dense_presence_head"
                )
            ):
                parameter.requires_grad_(True)
                surface_trainable.append(parameter)
        parameter_groups.append({
            "params": surface_trainable, "lr": args.surface_learning_rate
        })
    optimizer = torch.optim.AdamW(parameter_groups, weight_decay=0.01)
    dataset = UCO3DRealKAdapter(
        args.uco3d_root, records,
        image_size=int(config["long_side"]),
        load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop",
        long_side=int(config["long_side"]),
        patch_size=int(config.get("patch_size", 14)),
        minimum_short_side=int(config.get("minimum_short_side", 168)),
    )

    cache = []
    feature_count = int(surface_config.get("teacher_points", 8192))
    visibility_size = int(surface_config.get("visibility_render_size", 196))
    condition_counts = [1, 2, 4, 8]
    for scene_index, record in enumerate(records):
        for k in condition_counts:
            sample = dataset.load_sample(
                record, step=700000 + scene_index, condition_count=k,
                target_count=1, policy="distributed",
            )
            if not sample.get("teacher_gaussian_available", False):
                continue
            prediction, _ = forward_real_k(vggt, sample["input"], device, dtype)
            base = scene_gaussians(prediction, sample["valid"])
            foreground = predicted_foreground_probability(
                prediction, sample["valid"], k,
                foreground_quantile=float(config.get("foreground_quantile", 0.90)),
            )
            _, provisional_frame, _ = canonical_visible_features(
                base, foreground, sample["valid"], k, feature_count
            )
            _, _, alignment, similarity = align_dataset_cameras(
                prediction, sample, provisional_frame, device,
                return_similarity=True, mode="pose_condition_sim3",
            )
            base_aligned = transform_gaussians_similarity(base, similarity, inverse=True)
            vggt_features, aligned_frame, input_metrics = canonical_visible_features(
                base_aligned, foreground, sample["valid"], k, feature_count
            )

            splats = sample["teacher_object_gaussians"]
            visibility = projected_center_visibility(
                splats, sample["condition_uco3d_cameras"], visibility_size, device,
                cell_size=int(surface_config.get("visibility_cell_size", 4)),
            ).any(dim=0).cpu()
            active = torch.isfinite(splats.means).all(dim=1)
            active &= torch.sigmoid(splats.opacities.flatten()) > 0.02
            visible_index = torch.nonzero(active & visibility, as_tuple=False)[:, 0]
            missing_index = torch.nonzero(active & ~visibility, as_tuple=False)[:, 0]
            if visible_index.numel() < 32 or missing_index.numel() < 32:
                continue
            teacher_input, _ = teacher_features(
                splats, visible_index, aligned_frame, feature_count, device
            )
            dense_target, target_quaternion = teacher_features(
                splats, missing_index, aligned_frame, feature_count, device
            )
            with torch.no_grad():
                teacher_latents = surface_model.encode(teacher_input[None])
            cache.append({
                "scene": record["sequence_name"], "k": k,
                "vggt_features": vggt_features[0].half().cpu(),
                "teacher_geometry": teacher_latents["geometry"][0].half().cpu(),
                "teacher_appearance": teacher_latents["appearance"][0].half().cpu(),
                "dense_target": dense_target.half().cpu(),
                "target_quaternion": target_quaternion.half().cpu(),
                "missing_count": int(missing_index.numel()),
                "rotation_error": alignment["condition_rotation_alignment_deg"],
                **input_metrics,
            })
            print(
                f"[cache {len(cache)}] scene={record['sequence_name']} K={k} "
                f"visible={visible_index.numel()} missing={missing_index.numel()} "
                f"rot={alignment['condition_rotation_alignment_deg']:.2f}", flush=True,
            )
            del prediction, base, foreground, teacher_latents
            torch.cuda.empty_cache()
    if not cache:
        raise RuntimeError("no valid Teacher/VGGT training pairs were cached")
    del vggt, dataset
    torch.cuda.empty_cache()

    steps = args.smoke_steps if args.smoke_steps > 0 else args.steps
    trace = []
    started = time.perf_counter()
    maximum_count = int(surface_model.dense_output_count or 65024)
    for step in range(1, steps + 1):
        item = cache[(step * 7919) % len(cache)]
        features = item["vggt_features"].float().to(device)[None]
        teacher_latents = {
            "geometry": item["teacher_geometry"].float().to(device)[None],
            "appearance": item["teacher_appearance"].float().to(device)[None],
        }
        dense_target = item["dense_target"].float().to(device)[None]
        target_quaternion = item["target_quaternion"].float().to(device)[None]
        optimizer.zero_grad(set_to_none=True)
        adapted = adapter(features)
        latents = surface_model.encode(adapted)
        prediction = surface_model.decode(latents, adapted)
        dense = dense_surface_losses(
            prediction, dense_target, target_quaternion,
            maximum=int(surface_config.get("dense_match_points", 512)),
        )
        target_count = min(item["missing_count"], maximum_count)
        count = F.smooth_l1_loss(
            torch.log1p(prediction["dense_predicted_count"].float()),
            torch.log1p(prediction["dense_predicted_count"].new_tensor([target_count])).float(),
        )
        presence = F.binary_cross_entropy(
            prediction["dense_presence_probability"].float(),
            prediction["dense_presence_probability"].new_ones(1),
        )
        latent = latent_loss(latents, teacher_latents)
        identity = F.smooth_l1_loss(adapted, features)
        loss = (
            2.0 * dense["geometry"] + 0.75 * dense["scale"]
            + 0.10 * dense["opacity"] + 0.15 * dense["color"]
            + 0.10 * dense["normal"] + 0.05 * dense["quaternion"]
            + 0.50 * latent + 0.50 * count + 0.02 * presence
            + 0.02 * identity
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite adapter loss at step {step}")
        loss.backward()
        trainable_parameters = [
            parameter
            for group in optimizer.param_groups
            for parameter in group["params"]
        ]
        gradient = torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"non-finite adapter gradient at step {step}")
        optimizer.step()
        row = {
            "step": step, "scene": item["scene"], "k": item["k"],
            "loss": float(loss.detach()), "latent": float(latent.detach()),
            "geometry": float(dense["geometry"].detach()),
            "chamfer": float(dense["chamfer"].detach()),
            "coverage_p95": float(dense["coverage_p95"].detach()),
            "precision_p95": float(dense["precision_p95"].detach()),
            "count": float(prediction["dense_predicted_count"][0].detach()),
            "target_count": target_count, "grad": float(gradient),
        }
        trace.append(row)
        if step == 1 or step % 10 == 0:
            print(
                f"[train {step}/{steps}] scene={item['scene']} K={item['k']} "
                f"loss={row['loss']:.4f} latent={row['latent']:.4f} "
                f"ch={row['chamfer']:.4f} cov={row['coverage_p95']:.4f} "
                f"count={row['count']:.0f}/{target_count} grad={row['grad']:.3f}",
                flush=True,
            )
        if step % args.checkpoint_every == 0 or step == steps:
            metadata = {
                "surface_checkpoint": str(args.surface_checkpoint),
                "cache_rows": len(cache), "train_scenes": args.train_scenes,
                "warm_start": warm_start, "test_split_accessed": False,
            }
            save_checkpoint(
                args.output / "last.pt", step, adapter, surface_model,
                optimizer, trace, metadata,
            )
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")

    summary = {
        "completed": True, "steps": steps, "cache_rows": len(cache),
        "elapsed_seconds": time.perf_counter() - started,
        "trainable_parameters": sum(p.numel() for p in trainable_parameters),
        "final": trace[-1], "test_split_accessed": False,
        "test_used_for_tuning": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
