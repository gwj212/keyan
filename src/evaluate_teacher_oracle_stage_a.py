#!/usr/bin/env python3
"""Stage-A Teacher oracle and Sim(3)/depth alignment audit.

The experiment is read-only: no model parameter is trained and the sealed test
split is never loaded.  It separates three questions that are otherwise easy
to conflate:

1. Does the official Teacher itself explain the held-out object mask/RGB?
2. Does the fitted uCO3D-to-VGGT Sim(3) preserve Teacher alpha and depth?
3. If aligned missing Teacher splats are inserted into the visible Gaussian
   pool, how much target-view headroom is actually available without damaging
   the input views?
"""

from __future__ import annotations

import argparse
import json
import math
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

from uco3d import render_splats
from uco3d.dataset_utils.data_types import join_uco3d_cameras_as_batch

from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from teacher_3d_complement import (
    _subset_splats,
    deterministic_spatial_sample,
    projected_visibility,
)
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_joint_gaussian_set_rectangular import (
    choose_records,
    gather_dense,
    mean,
    render_metric_rows,
    resized_view_tensors,
    scale_intrinsics,
    select_dense_indices,
)
from train_unified_teacher_gaussian import clone_dictionary, concatenate, proportional_hw
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from unified_gaussian_decoder import GAUSSIAN_KEYS
from visualize_unified_teacher_gaussian import panel, scalar_image, tensor_image


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=10)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--maximum-teacher-points", type=int, default=200000)
    parser.add_argument(
        "--camera-alignment-mode",
        type=str,
        default=None,
        help=(
            "Read-only override for the camera mapping under audit. This does "
            "not alter the source training configuration or any checkpoint."
        ),
    )
    return parser.parse_args()


def matrix_to_quaternion(rotation: torch.Tensor) -> torch.Tensor:
    """Convert one proper 3x3 rotation to a normalized wxyz quaternion."""

    r = rotation
    one = r.new_tensor(1.0)
    w = 0.5 * torch.sqrt((one + torch.trace(r)).clamp_min(1e-8))
    x = 0.5 * torch.sqrt((one + r[0, 0] - r[1, 1] - r[2, 2]).clamp_min(1e-8))
    y = 0.5 * torch.sqrt((one - r[0, 0] + r[1, 1] - r[2, 2]).clamp_min(1e-8))
    z = 0.5 * torch.sqrt((one - r[0, 0] - r[1, 1] + r[2, 2]).clamp_min(1e-8))
    x = torch.copysign(x, r[2, 1] - r[1, 2])
    y = torch.copysign(y, r[0, 2] - r[2, 0])
    z = torch.copysign(z, r[1, 0] - r[0, 1])
    return F.normalize(torch.stack((w, x, y, z)), dim=0)


def quaternion_multiply(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Hamilton product for normalized wxyz quaternions."""

    lw, lx, ly, lz = left.unbind(-1)
    rw, rx, ry, rz = right.unbind(-1)
    result = torch.stack((
        lw * rw - lx * rx - ly * ry - lz * rz,
        lw * rx + lx * rw + ly * rz - lz * ry,
        lw * ry - lx * rz + ly * rw + lz * rx,
        lw * rz + lx * ry - ly * rx + lz * rw,
    ), dim=-1)
    return F.normalize(result, dim=-1)


def transform_teacher(teacher, indices, similarity, device):
    indices = indices.to(teacher.means.device)
    scale = similarity["scale"].to(device).abs()
    rotation = similarity["rotation"].to(device)
    translation = similarity["translation"].to(device)
    means = teacher.means[indices].to(device)
    means = scale * (means @ rotation.T) + translation
    map_quaternion = matrix_to_quaternion(rotation)[None]
    quats = teacher.quats[indices].to(device)
    quats = quaternion_multiply(map_quaternion.expand_as(quats), quats)
    dc = teacher.sh0[indices].to(device).reshape(-1, 3)
    color = (0.28209479177387814 * dc + 0.5).clamp(0.0, 1.0)
    return {
        "xyz": means,
        "rotation": quats,
        "scale": torch.exp(teacher.scales[indices].to(device)).reshape(-1, 3) * scale,
        "opacity": torch.sigmoid(teacher.opacities[indices].to(device)).reshape(-1, 1),
        "color": color,
    }


def rasterize_depth(gaussians, extrinsic, intrinsic, bottom, size):
    from gsplat import rasterization

    height, width = int(size[0]), int(size[1])
    viewmat = torch.cat((extrinsic, bottom), dim=0).unsqueeze(0)
    rendered, alpha, _ = rasterization(
        means=gaussians["xyz"],
        quats=gaussians["rotation"],
        scales=gaussians["scale"],
        opacities=gaussians["opacity"].squeeze(-1),
        colors=gaussians["color"],
        viewmats=viewmat,
        Ks=intrinsic.unsqueeze(0),
        width=width,
        height=height,
        sh_degree=None,
        near_plane=0.01,
        far_plane=1e10,
        render_mode="ED",
    )
    return rendered[0, :, :, 0], alpha[0, :, :, 0]


def mask_iou(alpha, mask, threshold=0.5):
    prediction = alpha >= threshold
    target = mask >= 0.5
    intersection = (prediction & target).sum().float()
    union = (prediction | target).sum().float().clamp_min(1.0)
    return float(intersection / union)


def alpha_iou(left, right, threshold=0.1):
    a = left >= threshold
    b = right >= threshold
    return float((a & b).sum().float() / (a | b).sum().float().clamp_min(1.0))


def metric(rgb, alpha, target, object_mask, valid):
    values = view_metrics(rgb, alpha, target, object_mask, valid)
    return {key: float(value) for key, value in values.items() if key not in ("loss", "object_loss")}


def composite(foreground, alpha, background):
    return foreground + background * (1.0 - alpha[None])


def aggregate(rows):
    result = {}
    variants = ("base", "field", "oracle_missing", "teacher_aligned_full", "teacher_native_full")
    for k in sorted({int(row["k"]) for row in rows}):
        selected = [row for row in rows if int(row["k"]) == k]
        payload = {"count": len(selected)}
        for variant in variants:
            for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1", "object_alpha"):
                payload[f"{variant}_{key}"] = float(np.mean([r[variant][key] for r in selected]))
        for key in (
            "teacher_native_mask_iou", "teacher_aligned_mask_iou",
            "teacher_native_aligned_alpha_iou", "teacher_depth_relative_error",
            "condition_centre_alignment_error",
            "condition_centre_alignment_p95_error",
            "condition_rotation_alignment_deg",
            "condition_rotation_alignment_p95_deg",
            "condition_rotation_alignment_max_deg",
            "object_centre_alignment_error",
            "missing_teacher_count",
        ):
            payload[key] = float(np.mean([r[key] for r in selected]))
        payload["oracle_missing_psnr_delta"] = payload["oracle_missing_psnr"] - payload["base_psnr"]
        payload["oracle_missing_object_psnr_delta"] = payload["oracle_missing_object_psnr"] - payload["base_object_psnr"]
        payload["oracle_missing_input_psnr_delta"] = float(np.mean([
            r["oracle_missing_input_psnr"] - r["base_input_psnr"] for r in selected
        ]))
        result[f"k{k}"] = payload
    return result


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed test split guard is not active")
    records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    records = records[: max(1, min(args.max_scenes, len(records)))]
    args.output.mkdir(parents=True, exist_ok=True)
    run_config = {
        "stage": "teacher_oracle_stage_a",
        "source_config": str(args.config),
        "validation_scenes": len(records),
        "condition_counts": args.condition_counts,
        "maximum_teacher_points": args.maximum_teacher_points,
        "camera_alignment_mode": (
            args.camera_alignment_mode
            or str(config.get("camera_alignment_mode", "hybrid_condition_sim3"))
        ),
        "test_split_accessed": False,
    }
    (args.output / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.initial_field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, warm_start = load_model_and_field(model_args, config, device)
    field.requires_grad_(False).eval()
    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        records,
        image_size=int(config["long_side"]),
        load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop",
        long_side=int(config["long_side"]),
        patch_size=int(config.get("patch_size", 14)),
        minimum_short_side=int(config.get("minimum_short_side", 168)),
    )

    rows = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    total = len(records) * len(args.condition_counts)
    completed = 0
    for scene_index, record in enumerate(records):
        for k in args.condition_counts:
            completed += 1
            step = 300000 + scene_index
            sample = adapter.load_sample(
                record,
                step=step,
                condition_count=int(k),
                target_count=int(config["target_views"]),
                policy="distributed" if (step // max(int(k), 1)) % 2 == 0 else "clustered",
            )
            if not sample.get("teacher_gaussian_available", False):
                print(f"[skip {completed}/{total}] scene={record['sequence_name']} K={k} teacher unavailable", flush=True)
                continue
            source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
            render_hw = proportional_hw(source_hw, int(config["render_long_side"]))
            with torch.inference_mode():
                prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
                completion, _, _, frame, _ = decode_field(
                    field, prediction, tokens, sample, config,
                    posterior_tokens=None, sample_latent=False, force_prior=True,
                )
                selections = select_dense_indices(
                    prediction, sample["valid"], int(config["base_budget_per_view"])
                )
                base = clone_dictionary(gather_dense(prediction, selections))
                field_set = concatenate(base, clone_dictionary(completion))
                camera_alignment_mode = (
                    args.camera_alignment_mode
                    or str(config.get("camera_alignment_mode", "hybrid_condition_sim3"))
                )
                target_extrinsics, target_intrinsics, alignment, similarity = align_dataset_cameras(
                    prediction, sample, frame, device, return_similarity=True,
                    mode=camera_alignment_mode,
                )
                target_intrinsics_render = scale_intrinsics(target_intrinsics, source_hw, render_hw)
                target_bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
                condition_extrinsics, condition_intrinsics, condition_bottom = prepare_cameras(
                    prediction, render_hw, source_hw=source_hw
                )
                targets, masks, valids = resized_view_tensors(
                    sample["target_gt"], sample["target_mask"], sample["target_valid"], render_hw, device
                )

                teacher = sample["teacher_object_gaussians"]
                visibility, native_full_alpha = projected_visibility(
                    teacher,
                    sample["condition_uco3d_cameras"] + sample["target_uco3d_cameras"],
                    render_hw,
                    device,
                )
                condition_count = len(sample["condition_uco3d_cameras"])
                condition_visible = visibility[:condition_count].any(dim=0)
                target_visible = visibility[condition_count:].any(dim=0)
                missing_indices = torch.nonzero(target_visible & ~condition_visible, as_tuple=False)[:, 0]
                missing_original_count = int(missing_indices.numel())
                missing_indices = deterministic_spatial_sample(
                    teacher.means.to(device), missing_indices, args.maximum_teacher_points
                )
                full_indices = torch.arange(len(teacher), device=device)
                full_indices = deterministic_spatial_sample(
                    teacher.means.to(device), full_indices, args.maximum_teacher_points
                )
                teacher_missing = transform_teacher(teacher, missing_indices, similarity, device)
                teacher_full = transform_teacher(teacher, full_indices, similarity, device)
                oracle_missing_set = concatenate(base, teacher_missing)

                base_rgb, base_alpha = rasterize(
                    base, target_extrinsics[0], target_intrinsics_render[0], target_bottom, render_hw
                )
                field_rgb, field_alpha = rasterize(
                    field_set, target_extrinsics[0], target_intrinsics_render[0], target_bottom, render_hw
                )
                oracle_rgb, oracle_alpha = rasterize(
                    oracle_missing_set, target_extrinsics[0], target_intrinsics_render[0], target_bottom, render_hw
                )
                aligned_teacher_rgb, aligned_teacher_alpha = rasterize(
                    teacher_full, target_extrinsics[0], target_intrinsics_render[0], target_bottom, render_hw
                )
                aligned_teacher_depth, _ = rasterize_depth(
                    teacher_full, target_extrinsics[0], target_intrinsics_render[0], target_bottom, render_hw
                )
                aligned_composite = composite(aligned_teacher_rgb, aligned_teacher_alpha, base_rgb)
                aligned_composite_alpha = 1.0 - (1.0 - base_alpha) * (1.0 - aligned_teacher_alpha)

                native_depth_render, native_alpha_render, _ = render_splats(
                    cameras=join_uco3d_cameras_as_batch(sample["target_uco3d_cameras"]),
                    splats=teacher,
                    render_size=render_hw,
                    device=str(device),
                    near_plane=0.01,
                    render_mode="ED",
                )
                native_rgb_render, native_rgb_alpha, _ = render_splats(
                    cameras=join_uco3d_cameras_as_batch(sample["target_uco3d_cameras"]),
                    splats=teacher,
                    render_size=render_hw,
                    device=str(device),
                    near_plane=0.01,
                )
                native_depth = native_depth_render[0, ..., 0] * similarity["scale"].abs()
                native_alpha = native_alpha_render[0, ..., 0]
                native_rgb = native_rgb_render[0, ..., :3].permute(2, 0, 1).clamp(0, 1)
                native_composite = composite(native_rgb, native_alpha, base_rgb)
                native_composite_alpha = 1.0 - (1.0 - base_alpha) * (1.0 - native_alpha)

                base_input_loss, base_input_rows = render_metric_rows(
                    base, condition_extrinsics, condition_intrinsics, condition_bottom,
                    sample["condition_gt"], sample["condition_mask"], sample["valid"],
                    render_hw, list(range(int(k))),
                )
                oracle_input_loss, oracle_input_rows = render_metric_rows(
                    oracle_missing_set, condition_extrinsics, condition_intrinsics, condition_bottom,
                    sample["condition_gt"], sample["condition_mask"], sample["valid"],
                    render_hw, list(range(int(k))),
                )

            target, object_mask, valid = targets[0], masks[0], valids[0]
            metrics = {
                "base": metric(base_rgb, base_alpha, target, object_mask, valid),
                "field": metric(field_rgb, field_alpha, target, object_mask, valid),
                "oracle_missing": metric(oracle_rgb, oracle_alpha, target, object_mask, valid),
                "teacher_aligned_full": metric(aligned_composite, aligned_composite_alpha, target, object_mask, valid),
                "teacher_native_full": metric(native_composite, native_composite_alpha, target, object_mask, valid),
            }
            overlap = (
                (native_alpha > 0.05) & (aligned_teacher_alpha > 0.05)
                & torch.isfinite(native_depth) & torch.isfinite(aligned_teacher_depth)
                & (native_depth > 1e-5) & (aligned_teacher_depth > 1e-5)
            )
            if int(overlap.sum()) > 0:
                depth_relative_error = float(
                    ((native_depth[overlap] - aligned_teacher_depth[overlap]).abs()
                     / native_depth[overlap].abs().clamp_min(1e-4)).median()
                )
            else:
                depth_relative_error = float("nan")
            native_mask_iou = mask_iou(native_alpha, object_mask)
            aligned_mask_iou = mask_iou(aligned_teacher_alpha, object_mask)
            native_aligned_iou = alpha_iou(native_alpha, aligned_teacher_alpha)
            scene = record["sequence_name"]
            destination = args.output / "comparisons" / scene / f"k{k}"
            destination.mkdir(parents=True, exist_ok=True)
            display_hw = source_hw
            panel([(f"Input {i}", tensor_image(image)) for i, image in enumerate(sample["input"])], destination / "inputs.png")
            filename = (
                f"target_00_base{metrics['base']['psnr']:.2f}_"
                f"field{metrics['field']['psnr']:.2f}_"
                f"oracle{metrics['oracle_missing']['psnr']:.2f}.png"
            )
            panel([
                ("Target GT", tensor_image(target, display_hw)),
                (f"VGGT base | {metrics['base']['psnr']:.2f}dB", tensor_image(base_rgb, display_hw)),
                (f"Learned field | {metrics['field']['psnr']:.2f}dB", tensor_image(field_rgb, display_hw)),
                (f"Base + Teacher missing | {metrics['oracle_missing']['psnr']:.2f}dB", tensor_image(oracle_rgb, display_hw)),
                (f"Aligned Teacher full | IoU {aligned_mask_iou:.2f}", tensor_image(aligned_composite, display_hw)),
                (f"Native Teacher full | IoU {native_mask_iou:.2f}", tensor_image(native_composite, display_hw)),
            ], destination / filename)
            depth_scale = torch.quantile(native_depth[native_depth > 0], 0.95).clamp_min(1e-4) if (native_depth > 0).any() else native_depth.new_tensor(1.0)
            panel([
                ("GT object mask", scalar_image(object_mask, display_hw)),
                ("Native Teacher alpha", scalar_image(native_alpha, display_hw)),
                ("Aligned Teacher alpha", scalar_image(aligned_teacher_alpha, display_hw)),
                ("Native Teacher depth", scalar_image(native_depth / depth_scale, display_hw, heat=True)),
                ("Aligned Teacher depth", scalar_image(aligned_teacher_depth / depth_scale, display_hw, heat=True)),
                ("Oracle missing alpha", scalar_image(oracle_alpha, display_hw)),
            ], destination / "geometry_alignment.png")

            row = {
                "scene": scene,
                "k": int(k),
                "input_hw": list(source_hw),
                "render_hw": list(render_hw),
                **metrics,
                "base_input_psnr": mean(base_input_rows, "psnr"),
                "oracle_missing_input_psnr": mean(oracle_input_rows, "psnr"),
                "teacher_count": int(len(teacher)),
                "missing_teacher_count_original": missing_original_count,
                "missing_teacher_count": int(missing_indices.numel()),
                "teacher_native_mask_iou": native_mask_iou,
                "teacher_aligned_mask_iou": aligned_mask_iou,
                "teacher_native_aligned_alpha_iou": native_aligned_iou,
                "teacher_depth_relative_error": depth_relative_error,
                "condition_centre_alignment_error": float(alignment["condition_centre_alignment_error"]),
                "condition_centre_alignment_p95_error": float(
                    alignment["condition_centre_alignment_p95_error"]
                ),
                "condition_rotation_alignment_deg": float(alignment["condition_rotation_alignment_deg"]),
                "condition_rotation_alignment_p95_deg": float(
                    alignment["condition_rotation_alignment_p95_deg"]
                ),
                "condition_rotation_alignment_max_deg": float(
                    alignment["condition_rotation_alignment_max_deg"]
                ),
                "object_centre_alignment_error": float(
                    alignment["object_centre_alignment_error"]
                ),
                "similarity_scale": float(similarity["scale"]),
                "comparison": str((destination / filename).relative_to(args.output)),
            }
            rows.append(row)
            (args.output / "rows.partial.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(
                f"[eval {completed}/{total}] scene={scene} K={k} "
                f"base={metrics['base']['psnr']:.3f} field={metrics['field']['psnr']:.3f} "
                f"oracle={metrics['oracle_missing']['psnr']:.3f} "
                f"native_iou={native_mask_iou:.3f} aligned_iou={aligned_mask_iou:.3f} "
                f"alpha_iou={native_aligned_iou:.3f} depth_rel={depth_relative_error:.4f}",
                flush=True,
            )
            torch.cuda.empty_cache()

    summary = {
        "stage": "teacher_oracle_stage_a",
        "completed": True,
        "rows": len(rows),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "aggregate": aggregate(rows),
        "warm_start": warm_start,
        "camera_alignment_mode": (
            args.camera_alignment_mode
            or str(config.get("camera_alignment_mode", "hybrid_condition_sim3"))
        ),
        "test_split_accessed": False,
        "test_used_for_tuning": False,
    }
    (args.output / "metrics.json").write_text(json.dumps({"rows": rows}, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
