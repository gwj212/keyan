#!/usr/bin/env python3
"""Read-only Stage-B gate for v11 surface completion on frozen VGGT input.

No parameter is optimized.  The script answers one question before any new
training is allowed: does the old continuous surface-split prior remain a
coherent 3D generator when its visible input comes from VGGT rather than the
Teacher Gaussian set?
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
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
from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from surface_split_vggt_adapter import (
    SurfaceFeatureAdapter,
    canonical_visible_features,
    decode_surface_split_completion,
    load_surface_split_model,
    transform_gaussians_similarity,
    transform_object_frame,
)
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_geodiff_vggt_stage1 import scene_gaussians
from train_joint_gaussian_set_rectangular import choose_records, scale_intrinsics
from train_unified_teacher_gaussian import concatenate, proportional_hw
from train_visibility_complement_field import load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from visibility_complement_field import gate_visibility_complement
from visualize_unified_teacher_gaussian import panel, tensor_image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--surface-checkpoint", type=Path, required=True)
    parser.add_argument("--surface-adapter", type=Path)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=3)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--target-views", type=int, default=2)
    parser.add_argument("--render-long-side", type=int, default=280)
    return parser.parse_args()


def mean(rows, key):
    return float(np.mean([float(row[key]) for row in rows]))


def render_views(gaussians, extrinsics, intrinsics, bottom, images, masks, valids, hw):
    targets = F.interpolate(
        images.float().to(extrinsics.device), hw,
        mode="bilinear", align_corners=False, antialias=True,
    )
    object_masks = F.interpolate(
        masks[:, None].float().to(extrinsics.device), hw, mode="nearest"
    )[:, 0]
    valid_masks = F.interpolate(
        valids[:, None].float().to(extrinsics.device), hw, mode="nearest"
    )[:, 0]
    rows, rgbs, alphas = [], [], []
    for index in range(len(extrinsics)):
        rgb, alpha = rasterize(
            gaussians, extrinsics[index], intrinsics[index], bottom, hw
        )
        metric = view_metrics(
            rgb, alpha, targets[index], object_masks[index], valid_masks[index]
        )
        rows.append({
            key: value for key, value in metric.items()
            if key not in ("loss", "object_loss", "object_dssim_loss")
        })
        rgbs.append(rgb)
        alphas.append(alpha)
    return rows, rgbs, alphas, targets


def aggregate(rows):
    result = {}
    for k in sorted({int(row["k"]) for row in rows}):
        selected = [row for row in rows if int(row["k"]) == k]
        payload = {"count": len(selected)}
        for prefix in ("base_target", "surface_target", "base_input", "surface_input"):
            for metric in ("psnr", "ssim", "l1", "object_psnr", "object_l1", "object_alpha"):
                payload[f"{prefix}_{metric}"] = mean(selected, f"{prefix}_{metric}")
        payload["target_object_psnr_delta"] = (
            payload["surface_target_object_psnr"]
            - payload["base_target_object_psnr"]
        )
        payload["input_psnr_delta"] = (
            payload["surface_input_psnr"] - payload["base_input_psnr"]
        )
        for metric in (
            "surface_output_count", "surface_presence_probability",
            "surface_mean_split_level", "surface_mean_opacity",
            "surface_visible_fraction", "condition_rotation_alignment_deg",
            "condition_centre_alignment_error",
        ):
            payload[metric] = mean(selected, metric)
        result[f"k{k}"] = payload
    return result


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    records = records[: max(1, min(args.max_scenes, len(records)))]
    args.output.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.initial_field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, _, warm_start = load_model_and_field(model_args, config, device)
    surface_model, surface_config = load_surface_split_model(
        args.surface_checkpoint, device
    )
    feature_adapter = None
    if args.surface_adapter is not None:
        feature_adapter = SurfaceFeatureAdapter().to(device).eval()
        adapter_checkpoint = torch.load(args.surface_adapter, map_location="cpu")
        feature_adapter.load_state_dict(adapter_checkpoint["adapter"])
        if "surface_head" in adapter_checkpoint:
            surface_model.load_state_dict(
                adapter_checkpoint["surface_head"], strict=False
            )
        feature_adapter.requires_grad_(False)
    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        records,
        image_size=int(config["long_side"]),
        load_teacher_gaussians=False,
        preprocess_mode="vggt_long_side_crop",
        long_side=int(config["long_side"]),
        patch_size=int(config.get("patch_size", 14)),
        minimum_short_side=int(config.get("minimum_short_side", 168)),
    )

    rows = []
    started = time.perf_counter()
    total = len(records) * len(args.condition_counts)
    completed = 0
    for scene_index, record in enumerate(records):
        for k in args.condition_counts:
            completed += 1
            step = 410000 + scene_index
            sample = adapter.load_sample(
                record, step=step, condition_count=k,
                target_count=args.target_views, policy="distributed",
            )
            prediction, _ = forward_real_k(model, sample["input"], device, dtype)
            base = scene_gaussians(prediction, sample["valid"])
            foreground = predicted_foreground_probability(
                prediction, sample["valid"], k,
                foreground_quantile=float(config.get("foreground_quantile", 0.90)),
            )
            # Estimate a provisional object centre in the VGGT gauge so the
            # paired condition cameras can recover the dataset<->VGGT Sim(3).
            # Decode in the aligned dataset gauge used to train v11, then map
            # the resulting Gaussians back to VGGT for gating and rendering.
            _, provisional_frame, _ = canonical_visible_features(
                base, foreground, sample["valid"], k,
                int(surface_config.get("teacher_points", 8192)),
            )
            target_extrinsics, target_intrinsics, alignment, similarity = (
                align_dataset_cameras(
                    prediction, sample, provisional_frame, device,
                    return_similarity=True, mode="pose_condition_sim3",
                )
            )
            base_aligned = transform_gaussians_similarity(
                base, similarity, inverse=True
            )
            completion_aligned, aligned_frame, surface_metrics = (
                decode_surface_split_completion(
                    surface_model, surface_config, base_aligned, foreground,
                    sample["valid"], k, feature_adapter=feature_adapter,
                )
            )
            completion = transform_gaussians_similarity(
                completion_aligned, similarity, inverse=False
            )
            frame = transform_object_frame(aligned_frame, similarity)
            gated, missing = gate_visibility_complement(
                completion, prediction, foreground, k, frame,
                # Reuse the input-safe sparse-completion gate rather than
                # allowing v11's known over-large scale tail to cover a real
                # condition view.  The decoder is still evaluated in full in
                # the surface-only panel and scale diagnostics.
                object_scale_cap_ratio=0.08,
                object_silhouette_power=1.0,
                object_silhouette_margin_px=0,
                object_footprint_sigma=3.0,
                object_opacity_multiplier=0.20 if k == 1 else 0.50,
                background_scale_cap_ratio=0.02,
                background_opacity_multiplier=0.0,
                apply_visibility_gate=True,
                image_hw=tuple(int(value) for value in sample["input"].shape[-2:]),
            )
            final = concatenate(base, gated)
            source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
            render_hw = proportional_hw(source_hw, args.render_long_side)
            target_intrinsics = scale_intrinsics(
                target_intrinsics, source_hw, render_hw
            )
            target_bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
            base_target, base_target_rgb, _, targets = render_views(
                base, target_extrinsics, target_intrinsics, target_bottom,
                sample["target_gt"], sample["target_mask"], sample["target_valid"],
                render_hw,
            )
            surface_target, surface_target_rgb, _, _ = render_views(
                final, target_extrinsics, target_intrinsics, target_bottom,
                sample["target_gt"], sample["target_mask"], sample["target_valid"],
                render_hw,
            )
            _, completion_rgb, completion_alpha, _ = render_views(
                gated, target_extrinsics, target_intrinsics, target_bottom,
                sample["target_gt"], sample["target_mask"], sample["target_valid"],
                render_hw,
            )

            condition_extrinsics, condition_intrinsics, condition_bottom = prepare_cameras(
                prediction, render_hw, source_hw=source_hw
            )
            base_input, _, _, _ = render_views(
                base, condition_extrinsics[:k], condition_intrinsics[:k], condition_bottom,
                sample["condition_gt"], sample["condition_mask"], sample["valid"],
                render_hw,
            )
            surface_input, _, _, _ = render_views(
                final, condition_extrinsics[:k], condition_intrinsics[:k], condition_bottom,
                sample["condition_gt"], sample["condition_mask"], sample["valid"],
                render_hw,
            )
            row = {
                "scene": record["sequence_name"], "k": int(k),
                **{f"base_target_{key}": mean(base_target, key) for key in base_target[0]},
                **{f"surface_target_{key}": mean(surface_target, key) for key in surface_target[0]},
                **{f"base_input_{key}": mean(base_input, key) for key in base_input[0]},
                **{f"surface_input_{key}": mean(surface_input, key) for key in surface_input[0]},
                **surface_metrics,
                "surface_visible_fraction": float((missing > 0.5).float().mean()),
                "condition_rotation_alignment_deg": float(
                    alignment["condition_rotation_alignment_deg"]
                ),
                "condition_centre_alignment_error": float(
                    alignment["condition_centre_alignment_error"]
                ),
            }
            rows.append(row)
            destination = args.output / "comparisons" / record["sequence_name"] / f"k{k}"
            destination.mkdir(parents=True, exist_ok=True)
            panel([
                ("Input GT 0", tensor_image(sample["input"][0])),
                ("Target GT", tensor_image(targets[0], render_hw)),
                (f"Frozen VGGT | obj {base_target[0]['object_psnr']:.2f}", tensor_image(base_target_rgb[0], render_hw)),
                ("v11 surface only", tensor_image(completion_rgb[0], render_hw)),
                (f"VGGT + v11 | obj {surface_target[0]['object_psnr']:.2f}", tensor_image(surface_target_rgb[0], render_hw)),
                ("v11 surface alpha", tensor_image(completion_alpha[0][None].repeat(3, 1, 1), render_hw)),
            ], destination / "target_00.png")
            (args.output / "rows.partial.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(
                f"[eval {completed}/{total}] scene={record['sequence_name']} K={k} "
                f"obj={row['base_target_object_psnr']:.3f}->{row['surface_target_object_psnr']:.3f} "
                f"input={row['base_input_psnr']:.3f}->{row['surface_input_psnr']:.3f} "
                f"surface_n={row['surface_output_count']} split={row['surface_mean_split_level']:.2f}",
                flush=True,
            )
            torch.cuda.empty_cache()

    summary = {
        "stage": "v11_surface_split_vggt_stage_b",
        "completed": True,
        "rows": len(rows),
        "elapsed_seconds": time.perf_counter() - started,
        "aggregate": aggregate(rows),
        "warm_start": warm_start,
        "camera_alignment_mode": "pose_condition_sim3",
        "surface_checkpoint": str(args.surface_checkpoint),
        "surface_adapter": (
            None if args.surface_adapter is None else str(args.surface_adapter)
        ),
        "optimization_steps": 0,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
    }
    (args.output / "metrics.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

