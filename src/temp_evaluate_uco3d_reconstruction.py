#!/usr/bin/env python3
"""Temporary, reconstruction-only VGGT-G evaluation on uCO3D.

This script intentionally does not import or instantiate an image-generation
model.  It evaluates the Gaussian reconstruction produced by the supplied
VGGT checkpoint from K real input views and renders held-out real cameras.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw


PROJECT = Path("/root/genvggt360")
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"),
    str(VENDOR / "uco3d"),
    str(VENDOR),
    "/root/vggt",
    "/root/genvggt360/vendor",
]

from tools import reconstruction as rp
from completion_head import (
    estimate_anisotropic_frame,
    predicted_foreground_probability,
)
from gaussian_render_helpers import prepare_cameras
from train_anisotropic_real_k import (
    align_dataset_cameras,
    forward_real_k,
    render_external,
)
from train_geodiff_vggt_stage1 import scene_gaussians
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from vggt.models.vggt import VGGT


METRIC_KEYS = (
    "psnr",
    "ssim",
    "l1",
    "object_psnr",
    "object_l1",
    "object_alpha",
    "empty_view",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--target-views", type=int, default=4)
    parser.add_argument("--render-size", type=int, default=256)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--scene-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-comparisons", action="store_true")
    return parser.parse_args()


def dump_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def finite_mean(values) -> float:
    values = [float(value) for value in values if math.isfinite(float(value))]
    return float(sum(values) / len(values)) if values else float("nan")


def metric_average(rows: list[dict]) -> dict:
    return {key: finite_mean(row[key] for row in rows) for key in METRIC_KEYS}


def tensor_summary(value: torch.Tensor, prefix: str) -> dict:
    value = value.detach().float()
    finite = value[torch.isfinite(value)]
    if finite.numel() == 0:
        return {
            f"{prefix}_mean": float("nan"),
            f"{prefix}_std": float("nan"),
            f"{prefix}_min": float("nan"),
            f"{prefix}_max": float("nan"),
        }
    return {
        f"{prefix}_mean": float(finite.mean()),
        f"{prefix}_std": float(finite.std(unbiased=False)),
        f"{prefix}_min": float(finite.min()),
        f"{prefix}_max": float(finite.max()),
    }


def reconstruction_summary(prediction: dict, sample: dict) -> dict:
    gaussians = scene_gaussians(prediction, sample["valid"])
    xyz = gaussians["xyz"]
    scale = gaussians["scale"]
    opacity = gaussians["opacity"]
    color = gaussians["color"]
    predicted_extrinsics, predicted_intrinsics, _ = prepare_cameras(prediction, 518)
    rotation = predicted_extrinsics[:, :3, :3]
    translation = predicted_extrinsics[:, :3, 3]
    centres = -(rotation.transpose(1, 2) @ translation[..., None]).squeeze(-1)
    bbox_min = xyz.amin(dim=0)
    bbox_max = xyz.amax(dim=0)
    target_valid_fraction = float(sample["target_valid"].float().mean())
    target_object_fraction = float(
        (sample["target_mask"].float() * sample["target_valid"].float()).mean()
    )
    result = {
        "num_gaussians": int(xyz.shape[0]),
        "active_gaussians_opacity_gt_0_1": int((opacity.reshape(-1) > 0.1).sum()),
        "active_gaussian_ratio_opacity_gt_0_1": float((opacity.reshape(-1) > 0.1).float().mean()),
        "valid_input_pixel_fraction": float(sample["valid"].float().mean()),
        "target_valid_pixel_fraction": target_valid_fraction,
        "target_object_pixel_fraction": target_object_fraction,
        "xyz_bbox_min": [float(value) for value in bbox_min],
        "xyz_bbox_max": [float(value) for value in bbox_max],
        "xyz_bbox_extent": [float(value) for value in (bbox_max - bbox_min)],
        "predicted_fx_mean": float(predicted_intrinsics[:, 0, 0].mean()),
        "predicted_fy_mean": float(predicted_intrinsics[:, 1, 1].mean()),
        "predicted_cx_mean": float(predicted_intrinsics[:, 0, 2].mean()),
        "predicted_cy_mean": float(predicted_intrinsics[:, 1, 2].mean()),
        "predicted_camera_radius_mean": float(torch.linalg.vector_norm(centres, dim=-1).mean()),
    }
    result.update(tensor_summary(scale, "gaussian_scale"))
    result.update(tensor_summary(opacity, "gaussian_opacity"))
    result.update(tensor_summary(color, "gaussian_color"))
    return result


def tensor_to_pil(value: torch.Tensor) -> Image.Image:
    array = (
        value.detach().float().clamp(0.0, 1.0).mul(255.0).byte()
        .permute(1, 2, 0).cpu().numpy()
    )
    return Image.fromarray(array, mode="RGB")


def save_comparison(
    path: Path,
    original: torch.Tensor,
    rendered: torch.Tensor,
    psnr: float,
    ssim: float,
) -> None:
    original_image = tensor_to_pil(original)
    rendered_image = tensor_to_pil(rendered)
    difference = tensor_to_pil(
        (original.detach().float().cpu() - rendered.detach().float().cpu()).abs()
    )
    width, height = original_image.size
    header = 30
    gap = 4
    canvas = Image.new("RGB", (width * 3 + gap * 2, height + header), "white")
    canvas.paste(original_image, (0, header))
    canvas.paste(rendered_image, (width + gap, header))
    canvas.paste(difference, ((width + gap) * 2, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), "Original", fill="black")
    draw.text((width + gap + 8, 8), "Render", fill="black")
    draw.text(
        ((width + gap) * 2 + 8, 8),
        f"Abs error | rPSNR={psnr:.2f} SSIM={ssim:.4f}",
        fill="black",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)


def flatten_row(scene_payload: dict) -> dict:
    row = {
        "scene": scene_payload["scene"],
        "condition_count": scene_payload["condition_count"],
        "condition_frames": ";".join(map(str, scene_payload["condition_frames"])),
        "target_frames": ";".join(map(str, scene_payload["target_frames"])),
        "inference_seconds": scene_payload["timing"]["inference_seconds"],
        "render_seconds": scene_payload["timing"]["render_seconds"],
    }
    row.update(scene_payload["metrics"])
    row.update(scene_payload["reconstruction_parameters"])
    row.update(scene_payload["camera_alignment"])
    for key, value in list(row.items()):
        if isinstance(value, (list, dict)):
            row[key] = json.dumps(value, ensure_ascii=False)
    return row


def aggregate_scene_payloads(payloads: list[dict], counts: list[int]) -> dict:
    result = {
        "number_of_scene_condition_runs": len(payloads),
        "number_of_unique_scenes": len({item["scene"] for item in payloads}),
        "by_condition_count": {},
    }
    scalar_parameter_keys = sorted(
        {
            key
            for item in payloads
            for key, value in item["reconstruction_parameters"].items()
            if isinstance(value, (int, float))
        }
    )
    for k in counts:
        selected = [item for item in payloads if item["condition_count"] == k]
        view_rows = [row for item in selected for row in item["views"]]
        result["by_condition_count"][f"k{k}"] = {
            "successful_scenes": len(selected),
            "successful_views": len(view_rows),
            "scene_macro_average_metrics": {
                key: finite_mean(item["metrics"][key] for item in selected)
                for key in METRIC_KEYS
            },
            "view_micro_average_metrics": metric_average(view_rows) if view_rows else {},
            "average_reconstruction_parameters": {
                key: finite_mean(item["reconstruction_parameters"][key] for item in selected)
                for key in scalar_parameter_keys
                if all(key in item["reconstruction_parameters"] for item in selected)
            },
            "average_inference_seconds": finite_mean(
                item["timing"]["inference_seconds"] for item in selected
            ),
            "average_render_seconds": finite_mean(
                item["timing"]["render_seconds"] for item in selected
            ),
        }
    result["all_condition_counts_combined"] = {
        "scene_macro_average_metrics": {
            key: finite_mean(item["metrics"][key] for item in payloads)
            for key in METRIC_KEYS
        },
        "average_reconstruction_parameters": {
            key: finite_mean(item["reconstruction_parameters"][key] for item in payloads)
            for key in scalar_parameter_keys
            if all(key in item["reconstruction_parameters"] for item in payloads)
        },
    }
    return result


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row})
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    comparisons_root = args.output / "comparisons"
    parameters_root = args.output / "parameters"
    per_scene_root = parameters_root / "per_scene"
    failures_path = parameters_root / "failures.jsonl"
    device = torch.device(args.device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    run_config = {
        "checkpoint": str(args.checkpoint),
        "uco3d_root": str(args.uco3d_root),
        "protocol_dir": str(args.protocol_dir),
        "split": "validation",
        "condition_counts": args.condition_counts,
        "target_views_per_scene_condition": args.target_views,
        "render_size": args.render_size,
        "seed": args.seed,
        "device": str(device),
        "dtype": str(dtype),
        "generation_used": False,
        "reconstruction_only": True,
        "selection_policy": "distributed",
        "comparison_layout": "Original | Render | Absolute error",
    }
    dump_json(parameters_root / "run_config.json", run_config)

    print("[setup] loading uCO3D validation protocol", flush=True)
    protocol = load_uco3d_protocol(args.protocol_dir)
    records = protocol["validation_scenes"][args.scene_offset :]
    if args.max_scenes > 0:
        records = records[: args.max_scenes]
    print(f"[setup] validation scenes selected: {len(records)}", flush=True)
    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        records,
        image_size=518,
        load_teacher_gaussians=False,
    )

    print(f"[setup] loading base VGGT model: {rp.DEFAULT_VGGT_MODEL}", flush=True)
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    checkpoint_meta = rp.load_reconstruction_checkpoint(model, args.checkpoint)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True
    run_config["checkpoint_metadata"] = checkpoint_meta
    dump_json(parameters_root / "run_config.json", run_config)
    print(f"[setup] checkpoint metadata: {checkpoint_meta}", flush=True)

    payloads: list[dict] = []
    failures: list[dict] = []
    total = len(records) * len(args.condition_counts)
    completed = 0
    run_started = time.perf_counter()

    for scene_index, record in enumerate(records):
        scene = record["scene"]
        safe_scene = scene.replace("/", "_")
        for k in args.condition_counts:
            completed += 1
            scene_json = per_scene_root / safe_scene / f"k{k}.json"
            if args.resume and scene_json.exists():
                payload = json.loads(scene_json.read_text())
                payloads.append(payload)
                print(f"[resume {completed}/{total}] {scene} K={k}", flush=True)
                continue
            print(f"[eval {completed}/{total}] scene={scene} K={k}", flush=True)
            try:
                sample = adapter.load_sample(
                    record,
                    step=200000 + scene_index,
                    condition_count=k,
                    target_count=args.target_views,
                    policy="distributed",
                )
                condition_frames = [int(view["frame_number"]) for view in sample["condition_views"]]
                target_frames = [int(view["frame_number"]) for view in sample["target_views"]]
                inference_started = time.perf_counter()
                prediction, _tokens = forward_real_k(model, sample["input"], device, dtype)
                torch.cuda.synchronize(device)
                inference_seconds = time.perf_counter() - inference_started

                with torch.inference_mode():
                    foreground = predicted_foreground_probability(
                        prediction, sample["valid"], k
                    )
                    frame = estimate_anisotropic_frame(
                        prediction, foreground, sample["valid"], k
                    )
                    target_extrinsics, target_intrinsics, alignment = align_dataset_cameras(
                        prediction,
                        sample,
                        frame,
                        device,
                        mode="hybrid_condition_sim3",
                    )
                    reconstruction_parameters = reconstruction_summary(prediction, sample)
                    render_started = time.perf_counter()
                    rows, values = render_external(
                        prediction,
                        sample,
                        None,
                        target_extrinsics,
                        target_intrinsics,
                        args.render_size,
                    )
                    torch.cuda.synchronize(device)
                    render_seconds = time.perf_counter() - render_started

                scene_dir = comparisons_root / safe_scene / f"k{k}"
                view_rows = []
                for slot, (row, value) in enumerate(zip(rows, values)):
                    original = F.interpolate(
                        sample["target_gt"][slot : slot + 1].float(),
                        (args.render_size, args.render_size),
                        mode="bilinear",
                        align_corners=False,
                        antialias=True,
                    )[0]
                    rendered = value[2]
                    frame_number = target_frames[slot]
                    filename = (
                        f"target_{slot:02d}_frame{frame_number:04d}_"
                        f"rpsnr{row['psnr']:.2f}_ssim{row['ssim']:.4f}.png"
                    )
                    if not args.no_comparisons:
                        save_comparison(
                            scene_dir / filename,
                            original,
                            rendered,
                            float(row["psnr"]),
                            float(row["ssim"]),
                        )
                    view_rows.append(
                        {
                            **{key: float(row[key]) for key in METRIC_KEYS},
                            "scene": scene,
                            "condition_count": k,
                            "target_slot": slot,
                            "target_frame": frame_number,
                            "comparison_file": str(scene_dir / filename),
                        }
                    )

                payload = {
                    "scene": scene,
                    "category": record.get("category"),
                    "condition_count": k,
                    "condition_frames": condition_frames,
                    "target_frames": target_frames,
                    "metrics": metric_average(view_rows),
                    "views": view_rows,
                    "reconstruction_parameters": reconstruction_parameters,
                    "camera_alignment": alignment,
                    "timing": {
                        "inference_seconds": inference_seconds,
                        "render_seconds": render_seconds,
                    },
                    "generation_used": False,
                }
                dump_json(scene_json, payload)
                payloads.append(payload)
                print(
                    f"[done {completed}/{total}] {scene} K={k} "
                    f"PSNR={payload['metrics']['psnr']:.3f} "
                    f"SSIM={payload['metrics']['ssim']:.4f} "
                    f"gaussians={reconstruction_parameters['num_gaussians']} "
                    f"infer={inference_seconds:.2f}s render={render_seconds:.2f}s",
                    flush=True,
                )
                del prediction, _tokens, foreground, frame, target_extrinsics, target_intrinsics
                del rows, values, sample
                torch.cuda.empty_cache()
            except Exception as exc:
                failure = {
                    "scene": scene,
                    "condition_count": k,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                failures.append(failure)
                failures_path.parent.mkdir(parents=True, exist_ok=True)
                with failures_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                print(f"[failed {completed}/{total}] {scene} K={k}: {exc!r}", flush=True)
                torch.cuda.empty_cache()

        aggregate = aggregate_scene_payloads(payloads, args.condition_counts)
        aggregate["elapsed_seconds"] = time.perf_counter() - run_started
        aggregate["failures_so_far"] = len(failures)
        dump_json(parameters_root / "aggregate_metrics.partial.json", aggregate)

    aggregate = aggregate_scene_payloads(payloads, args.condition_counts)
    aggregate.update(
        {
            "elapsed_seconds": time.perf_counter() - run_started,
            "requested_scene_condition_runs": total,
            "failed_scene_condition_runs": len(failures),
            "checkpoint": str(args.checkpoint),
            "split": "validation",
            "generation_used": False,
        }
    )
    dump_json(parameters_root / "aggregate_metrics.json", aggregate)
    dump_json(parameters_root / "all_scene_metrics.json", payloads)
    write_csv(parameters_root / "scene_metrics.csv", [flatten_row(item) for item in payloads])
    view_csv_rows = []
    for item in payloads:
        for row in item["views"]:
            view_csv_rows.append(row)
    write_csv(parameters_root / "view_metrics.csv", view_csv_rows)
    print(
        f"[complete] successful={len(payloads)}/{total} failures={len(failures)} "
        f"elapsed={aggregate['elapsed_seconds']:.1f}s",
        flush=True,
    )
    print(f"[complete] comparisons={comparisons_root}", flush=True)
    print(f"[complete] parameters={parameters_root}", flush=True)


if __name__ == "__main__":
    main()
