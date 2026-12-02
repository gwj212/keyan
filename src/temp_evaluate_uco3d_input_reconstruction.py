#!/usr/bin/env python3
"""Reconstruction-only uCO3D evaluation with training-style square crops.

Raw video frame -> aspect-preserving resize (short side 518, long side rounded
to a multiple of 14) -> 518x518 center crop -> input-view re-render.
No held-out target views, generated images, or external-camera alignment.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import random
import sys
import time
import traceback
from pathlib import Path

import cv2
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
from uco3d_real_k_adapter import load_uco3d_protocol
from vggt.models.vggt import VGGT
from vggt.utils.gs_optimizer import render_gaussians, ssim
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


METRIC_KEYS = ("psnr", "ssim", "lpips", "l1")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--scene-offset", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20261116)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--preprocess-mode",
        choices=("crop518", "resize_native"),
        default="crop518",
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--write-aggregate", action="store_true")
    return parser.parse_args()


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def finite_mean(values) -> float:
    values = [float(value) for value in values if math.isfinite(float(value))]
    return float(sum(values) / len(values)) if values else float("nan")


def choose_condition_frames(record: dict, count: int, step: int) -> list[int]:
    frames = [
        int(value)
        for value in record["geometry_audit"]["selected_frame_numbers"]
    ]
    seed = int(
        hashlib.sha256(f"{record['sequence_name']}:{step}".encode()).hexdigest()[:8],
        16,
    )
    start = random.Random(seed).randrange(len(frames))
    indices = [
        (start + round(index * len(frames) / count)) % len(frames)
        for index in range(count)
    ]
    indices = list(dict.fromkeys(indices))
    cursor = 0
    while len(indices) < count:
        candidate = (start + cursor) % len(frames)
        if candidate not in indices:
            indices.append(candidate)
        cursor += 1
    return [frames[index] for index in indices]


def decode_video_frames(video_path: Path, frame_numbers: list[int]) -> dict[int, Image.Image]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")
    images = {}
    try:
        for frame_number in sorted(set(frame_numbers)):
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
            ok, bgr = capture.read()
            if not ok or bgr is None:
                raise RuntimeError(f"cannot decode frame {frame_number}: {video_path}")
            images[frame_number] = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    return images


def resize_and_center_crop(image: Image.Image, size: int = 518) -> tuple[torch.Tensor, dict]:
    image = image.convert("RGB")
    source_width, source_height = image.size
    if source_width <= source_height:
        resized_width = size
        resized_height = max(
            size,
            int(round((source_height * size / source_width) / 14)) * 14,
        )
    else:
        resized_height = size
        resized_width = max(
            size,
            int(round((source_width * size / source_height) / 14)) * 14,
        )
    resized = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    left = (resized_width - size) // 2
    top = (resized_height - size) // 2
    cropped = resized.crop((left, top, left + size, top + size))
    array = np.asarray(cropped, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    transform = {
        "source_width": source_width,
        "source_height": source_height,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "crop_left": left,
        "crop_top": top,
        "output_width": size,
        "output_height": size,
        "scale_x": resized_width / source_width,
        "scale_y": resized_height / source_height,
    }
    return tensor, transform


def resize_preserve_aspect(image: Image.Image, short_side: int = 518) -> tuple[torch.Tensor, dict]:
    """Resize the short side to 518 and keep the complete native aspect ratio."""
    image = image.convert("RGB")
    source_width, source_height = image.size
    if source_width <= source_height:
        resized_width = short_side
        resized_height = max(
            14,
            int(round((source_height * short_side / source_width) / 14)) * 14,
        )
    else:
        resized_height = short_side
        resized_width = max(
            14,
            int(round((source_width * short_side / source_height) / 14)) * 14,
        )
    resized = image.resize((resized_width, resized_height), Image.Resampling.BICUBIC)
    array = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1).contiguous()
    transform = {
        "source_width": source_width,
        "source_height": source_height,
        "resized_width": resized_width,
        "resized_height": resized_height,
        "crop_left": 0,
        "crop_top": 0,
        "output_width": resized_width,
        "output_height": resized_height,
        "scale_x": resized_width / source_width,
        "scale_y": resized_height / source_height,
    }
    return tensor, transform


def tensor_to_pil(value: torch.Tensor) -> Image.Image:
    array = (
        value.detach().float().clamp(0.0, 1.0).mul(255.0).byte()
        .permute(1, 2, 0).cpu().numpy()
    )
    return Image.fromarray(array)


def save_comparison(
    path: Path,
    original: torch.Tensor,
    rendered: torch.Tensor,
    row: dict,
    original_label: str,
) -> None:
    original_image = tensor_to_pil(original)
    rendered_image = tensor_to_pil(rendered)
    width, height = original_image.size
    header = 30
    gap = 4
    canvas = Image.new("RGB", (width * 2 + gap, height + header), "white")
    canvas.paste(original_image, (0, header))
    canvas.paste(rendered_image, (width + gap, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), original_label, fill="black")
    draw.text(
        (width + gap + 8, 8),
        f"Render | rPSNR={row['psnr']:.2f} SSIM={row['ssim']:.4f}",
        fill="black",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, optimize=True)


def tensor_summary(value: torch.Tensor, prefix: str) -> dict:
    finite = value.detach().float()
    finite = finite[torch.isfinite(finite)]
    return {
        f"{prefix}_mean": float(finite.mean()),
        f"{prefix}_std": float(finite.std(unbiased=False)),
        f"{prefix}_min": float(finite.min()),
        f"{prefix}_max": float(finite.max()),
    }


def reconstruction_parameters(prediction: dict, extrinsics: torch.Tensor, intrinsics: torch.Tensor) -> dict:
    gaussians = {
        key: value[0].reshape(-1, value.shape[-1]).float()
        for key, value in prediction["gaussians"].items()
        if torch.is_tensor(value) and value.ndim == 4
    }
    xyz = gaussians["xyz"]
    opacity = gaussians["opacity"]
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    centres = -(rotation.transpose(1, 2) @ translation[..., None]).squeeze(-1)
    bbox_min = xyz.amin(0)
    bbox_max = xyz.amax(0)
    result = {
        "num_gaussians": int(len(xyz)),
        "active_gaussians_opacity_gt_0_1": int((opacity.reshape(-1) > 0.1).sum()),
        "active_gaussian_ratio_opacity_gt_0_1": float((opacity.reshape(-1) > 0.1).float().mean()),
        "xyz_bbox_min": [float(value) for value in bbox_min],
        "xyz_bbox_max": [float(value) for value in bbox_max],
        "xyz_bbox_extent": [float(value) for value in (bbox_max - bbox_min)],
        "predicted_fx_mean": float(intrinsics[:, 0, 0].mean()),
        "predicted_fy_mean": float(intrinsics[:, 1, 1].mean()),
        "predicted_cx_mean": float(intrinsics[:, 0, 2].mean()),
        "predicted_cy_mean": float(intrinsics[:, 1, 2].mean()),
        "predicted_camera_radius_mean": float(torch.linalg.vector_norm(centres, dim=-1).mean()),
    }
    result.update(tensor_summary(gaussians["scale"], "gaussian_scale"))
    result.update(tensor_summary(opacity, "gaussian_opacity"))
    result.update(tensor_summary(gaussians["color"], "gaussian_color"))
    return result


def render_metrics(prediction, images, lpips_model, device):
    height, width = images.shape[-2:]
    extrinsics, intrinsics = pose_encoding_to_extri_intri(
        prediction["pose_enc"].float(), (height, width)
    )
    extrinsics = extrinsics[0].float()
    intrinsics = intrinsics[0].float()
    gaussians = {
        key: value[0].reshape(-1, value.shape[-1]).float()
        for key, value in prediction["gaussians"].items()
        if torch.is_tensor(value) and value.ndim == 4
    }
    rows = []
    rendered_images = []
    for slot in range(len(images)):
        rendered = render_gaussians(
            gaussians["xyz"],
            gaussians["rotation"],
            gaussians["scale"],
            gaussians["opacity"],
            gaussians["color"],
            extrinsics[slot],
            intrinsics[slot],
            height,
            width,
        )
        target = images[slot].to(device)
        mse = F.mse_loss(rendered.float(), target.float())
        with torch.inference_mode():
            lpips_value = lpips_model(
                rendered[None].float() * 2.0 - 1.0,
                target[None].float() * 2.0 - 1.0,
            ).item()
        rows.append(
            {
                "psnr": float(-10.0 * torch.log10(mse.clamp_min(1e-10))),
                "ssim": float(ssim(rendered[None].float(), target[None].float())),
                "lpips": float(lpips_value),
                "l1": float(F.l1_loss(rendered.float(), target.float())),
            }
        )
        rendered_images.append(rendered.detach().cpu())
    return rows, rendered_images, extrinsics, intrinsics


def load_model(checkpoint: Path, device):
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    metadata = rp.load_reconstruction_checkpoint(model, checkpoint)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True
    return model, metadata


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def flatten_scene(payload: dict) -> dict:
    row = {
        "scene": payload["scene"],
        "category": payload.get("category"),
        "condition_count": payload["condition_count"],
        "frames": ";".join(map(str, payload["condition_frames"])),
        **payload["metrics"],
        **payload["reconstruction_parameters"],
        **payload["timing"],
    }
    for key, value in list(row.items()):
        if isinstance(value, (dict, list)):
            row[key] = json.dumps(value, ensure_ascii=False)
    return row


def aggregate_output(output: Path, counts: list[int]) -> dict:
    payloads = [
        json.loads(path.read_text())
        for path in sorted((output / "parameters/per_scene").glob("*/k*.json"))
    ]
    aggregate = {
        "successful_scene_condition_runs": len(payloads),
        "unique_scenes": len({item["scene"] for item in payloads}),
        "by_condition_count": {},
    }
    parameter_keys = sorted(
        {
            key
            for item in payloads
            for key, value in item["reconstruction_parameters"].items()
            if isinstance(value, (int, float))
        }
    )
    for count in counts:
        selected = [item for item in payloads if item["condition_count"] == count]
        views = [row for item in selected for row in item["views"]]
        aggregate["by_condition_count"][f"k{count}"] = {
            "successful_scenes": len(selected),
            "successful_views": len(views),
            "scene_macro_average_metrics": {
                key: finite_mean(item["metrics"][key] for item in selected)
                for key in METRIC_KEYS
            },
            "view_micro_average_metrics": {
                key: finite_mean(row[key] for row in views) for key in METRIC_KEYS
            },
            "average_reconstruction_parameters": {
                key: finite_mean(item["reconstruction_parameters"][key] for item in selected)
                for key in parameter_keys
                if selected and all(key in item["reconstruction_parameters"] for item in selected)
            },
            "average_timing": {
                key: finite_mean(item["timing"][key] for item in selected)
                for key in ("decode_preprocess_seconds", "inference_seconds", "render_metric_seconds")
            },
        }
    parameters = output / "parameters"
    dump_json(parameters / "aggregate_metrics.json", aggregate)
    dump_json(parameters / "all_scene_metrics.json", payloads)
    write_csv(parameters / "scene_metrics.csv", [flatten_scene(item) for item in payloads])
    write_csv(parameters / "view_metrics.csv", [row for item in payloads for row in item["views"]])
    return aggregate


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    parameters = args.output / "parameters"
    per_scene = parameters / "per_scene"
    comparisons = args.output / "comparisons"
    counts = [int(value) for value in args.condition_counts]
    if args.aggregate_only:
        print(json.dumps(aggregate_output(args.output, counts), indent=2), flush=True)
        return

    device = torch.device(args.device)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    protocol = load_uco3d_protocol(args.protocol_dir)
    records = protocol["validation_scenes"][args.scene_offset :]
    if args.max_scenes > 0:
        records = records[: args.max_scenes]
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    run_config = {
        "checkpoint": str(args.checkpoint),
        "split": "validation",
        "condition_counts": counts,
        "scene_offset": args.scene_offset,
        "number_of_scenes_in_this_run": len(records),
        "preprocess_mode": args.preprocess_mode,
        "preprocess": (
            "raw frame -> aspect-preserving short-side 518 -> long-side multiple of 14 -> center crop 518x518"
            if args.preprocess_mode == "crop518"
            else "raw frame -> aspect-preserving short-side 518 -> long-side multiple of 14; no crop"
        ),
        "evaluation": "input-view re-render using predicted cameras",
        "generation_used": False,
        "heldout_target_used": False,
        "external_camera_alignment_used": False,
        "comparison_layout": "cropped original | render",
    }
    dump_json(parameters / f"run_config_offset{args.scene_offset}.json", run_config)
    model, checkpoint_meta = load_model(args.checkpoint, device)
    import lpips
    lpips_model = lpips.LPIPS(net="vgg").to(device).eval()
    lpips_model.requires_grad_(False)
    run_config["checkpoint_metadata"] = checkpoint_meta
    dump_json(parameters / f"run_config_offset{args.scene_offset}.json", run_config)

    total = len(records) * len(counts)
    completed = 0
    failed = 0
    started = time.perf_counter()
    for scene_index, record in enumerate(records):
        scene = record["scene"]
        safe_scene = scene.replace("/", "_")
        frame_sets = {
            count: choose_condition_frames(record, count, 200000 + args.scene_offset + scene_index)
            for count in counts
        }
        all_frames = sorted({frame for frames in frame_sets.values() for frame in frames})
        video_path = args.uco3d_root / record["paths"]["rgb_video"]
        decode_started = time.perf_counter()
        decoded = decode_video_frames(video_path, all_frames)
        processed = {}
        transforms = {}
        for frame_number, image in decoded.items():
            preprocess = (
                resize_and_center_crop
                if args.preprocess_mode == "crop518"
                else resize_preserve_aspect
            )
            processed[frame_number], transforms[frame_number] = preprocess(image)
        decode_seconds = time.perf_counter() - decode_started

        for count in counts:
            completed += 1
            output_json = per_scene / safe_scene / f"k{count}.json"
            if args.resume and output_json.exists():
                print(f"[resume {completed}/{total}] {scene} K={count}", flush=True)
                continue
            print(f"[eval {completed}/{total}] scene={scene} K={count}", flush=True)
            try:
                frame_numbers = frame_sets[count]
                images = torch.stack([processed[number] for number in frame_numbers])
                inference_started = time.perf_counter()
                with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
                    prediction = model(images[None].to(device))
                torch.cuda.synchronize(device)
                inference_seconds = time.perf_counter() - inference_started

                metric_started = time.perf_counter()
                with torch.inference_mode():
                    rows, rendered, extrinsics, intrinsics = render_metrics(
                        prediction, images, lpips_model, device
                    )
                    parameters_summary = reconstruction_parameters(
                        prediction, extrinsics, intrinsics
                    )
                torch.cuda.synchronize(device)
                metric_seconds = time.perf_counter() - metric_started

                view_rows = []
                comparison_dir = comparisons / safe_scene / f"k{count}"
                for slot, (frame_number, row, render) in enumerate(zip(frame_numbers, rows, rendered)):
                    filename = (
                        f"input_{slot:02d}_frame{frame_number:04d}_"
                        f"rpsnr{row['psnr']:.2f}_ssim{row['ssim']:.4f}.png"
                    )
                    save_comparison(
                        comparison_dir / filename,
                        images[slot],
                        render,
                        row,
                        (
                            "Cropped original"
                            if args.preprocess_mode == "crop518"
                            else "Resized original"
                        ),
                    )
                    view_rows.append(
                        {
                            **row,
                            "scene": scene,
                            "condition_count": count,
                            "input_slot": slot,
                            "frame_number": frame_number,
                            "comparison_file": str(comparison_dir / filename),
                            "preprocess_transform": transforms[frame_number],
                        }
                    )

                payload = {
                    "scene": scene,
                    "category": record.get("category"),
                    "condition_count": count,
                    "condition_frames": frame_numbers,
                    "metrics": {
                        key: finite_mean(row[key] for row in rows) for key in METRIC_KEYS
                    },
                    "views": view_rows,
                    "reconstruction_parameters": parameters_summary,
                    "timing": {
                        "decode_preprocess_seconds": decode_seconds,
                        "inference_seconds": inference_seconds,
                        "render_metric_seconds": metric_seconds,
                    },
                    "generation_used": False,
                    "heldout_target_used": False,
                }
                dump_json(output_json, payload)
                print(
                    f"[done {completed}/{total}] {scene} K={count} "
                    f"PSNR={payload['metrics']['psnr']:.3f} "
                    f"SSIM={payload['metrics']['ssim']:.4f} "
                    f"LPIPS={payload['metrics']['lpips']:.4f} "
                    f"infer={inference_seconds:.2f}s render_metrics={metric_seconds:.2f}s",
                    flush=True,
                )
                del prediction, rows, rendered, extrinsics, intrinsics
                torch.cuda.empty_cache()
            except Exception as error:
                failed += 1
                failure = {
                    "scene": scene,
                    "condition_count": count,
                    "error": repr(error),
                    "traceback": traceback.format_exc(),
                }
                with (parameters / f"failures_offset{args.scene_offset}.jsonl").open(
                    "a", encoding="utf-8"
                ) as handle:
                    handle.write(json.dumps(failure, ensure_ascii=False) + "\n")
                print(f"[failed {completed}/{total}] {scene} K={count}: {error!r}", flush=True)
                prediction = None
                rows = None
                rendered = None
                extrinsics = None
                intrinsics = None
                gc.collect()
                torch.cuda.empty_cache()

    shard_summary = {
        "scene_offset": args.scene_offset,
        "scenes": len(records),
        "requested_scene_condition_runs": total,
        "failed_scene_condition_runs": failed,
        "elapsed_seconds": time.perf_counter() - started,
    }
    dump_json(parameters / f"shard_offset{args.scene_offset}_summary.json", shard_summary)
    if args.write_aggregate:
        aggregate_output(args.output, counts)
    print(f"[complete] {json.dumps(shard_summary)}", flush=True)


if __name__ == "__main__":
    main()
