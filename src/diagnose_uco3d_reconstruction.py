#!/usr/bin/env python3
"""Diagnose input-view reconstruction vs held-out-view evaluation on uCO3D."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
from train_anisotropic_real_k import forward_real_k, render_condition_metrics
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from vggt.models.vggt import VGGT
from vggt.utils.geometry import unproject_depth_map_to_point_map
from vggt.utils.gs_optimizer import render_gaussians, ssim
from vggt.utils.pose_enc import pose_encoding_to_extri_intri


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=3)
    return parser.parse_args()


def mean(rows, key):
    values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    return sum(values) / len(values)


def valid_crop_to_training_preprocess(images, valid):
    """Undo square padding, then reproduce load_and_preprocess_images(crop)."""
    converted = []
    boxes = []
    for image, mask in zip(images, valid):
        active = torch.nonzero(mask, as_tuple=False)
        y0, x0 = [int(value) for value in active.amin(0)]
        y1, x1 = [int(value) + 1 for value in active.amax(0)]
        cropped = image[:, y0:y1, x0:x1]
        height, width = cropped.shape[-2:]
        new_width = 518
        new_height = max(14, round(height * (new_width / width) / 14) * 14)
        cropped = F.interpolate(
            cropped[None],
            (new_height, new_width),
            mode="bicubic",
            align_corners=False,
        )[0].clamp(0.0, 1.0)
        if new_height > 518:
            top = (new_height - 518) // 2
            cropped = cropped[:, top : top + 518]
        converted.append(cropped)
        boxes.append([x0, y0, x1, y1])
    shapes = {tuple(value.shape) for value in converted}
    if len(shapes) != 1:
        raise RuntimeError(f"inconsistent converted shapes: {sorted(shapes)}")
    return torch.stack(converted), boxes


def input_rerender_metrics(model, images, device, dtype):
    prediction, tokens = forward_real_k(model, images, device, dtype)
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
        rows.append(
            {
                "psnr": float(-10.0 * torch.log10(mse.clamp_min(1e-10))),
                "ssim": float(ssim(rendered[None].float(), target[None].float())),
                "l1": float(F.l1_loss(rendered.float(), target.float())),
            }
        )
    result = {
        "shape": [int(height), int(width)],
        "num_gaussians": int(gaussians["xyz"].shape[0]),
        "psnr": mean(rows, "psnr"),
        "ssim": mean(rows, "ssim"),
        "l1": mean(rows, "l1"),
        "views": rows,
    }
    del prediction, tokens, gaussians
    torch.cuda.empty_cache()
    return result


def main():
    args = parse_args()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    protocol = load_uco3d_protocol(args.protocol_dir)
    records = protocol["validation_scenes"][: args.scenes]
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, records, image_size=518, load_teacher_gaussians=False
    )

    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    checkpoint_meta = rp.load_reconstruction_checkpoint(model, args.checkpoint)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True

    rows = []
    for scene_index, record in enumerate(records):
        for k in (1, 4, 8):
            print(f"DIAG scene={record['scene']} K={k}", flush=True)
            sample = adapter.load_sample(
                record,
                step=200000 + scene_index,
                condition_count=k,
                target_count=4,
                policy="distributed",
            )

            padded_prediction, padded_tokens = forward_real_k(
                model, sample["input"], device, dtype
            )
            with torch.inference_mode():
                padded_rows = render_condition_metrics(
                    padded_prediction, sample, None, 518
                )
            padded = {
                "shape": list(sample["input"].shape[-2:]),
                "valid_fraction": float(sample["valid"].float().mean()),
                "psnr": mean(padded_rows, "psnr"),
                "ssim": mean(padded_rows, "ssim"),
                "l1": mean(padded_rows, "l1"),
            }
            del padded_prediction, padded_tokens
            torch.cuda.empty_cache()

            cropped_images, boxes = valid_crop_to_training_preprocess(
                sample["input"], sample["valid"]
            )
            cropped = input_rerender_metrics(
                model, cropped_images, device, dtype
            )
            rows.append(
                {
                    "scene": record["scene"],
                    "condition_count": k,
                    "source_video_size": [1280, 720]
                    if record["sequence_name"] == "1-1709-66634"
                    else None,
                    "square_pad_valid_boxes": boxes,
                    "padded_uco3d_input_rerender": padded,
                    "training_style_crop_input_rerender": cropped,
                }
            )
            print(
                f"  pad PSNR={padded['psnr']:.3f} SSIM={padded['ssim']:.4f} "
                f"crop PSNR={cropped['psnr']:.3f} SSIM={cropped['ssim']:.4f}",
                flush=True,
            )

    aggregate = {}
    for k in (1, 4, 8):
        selected = [row for row in rows if row["condition_count"] == k]
        aggregate[f"k{k}"] = {}
        for variant in (
            "padded_uco3d_input_rerender",
            "training_style_crop_input_rerender",
        ):
            aggregate[f"k{k}"][variant] = {
                metric: mean([item[variant] for item in selected], metric)
                for metric in ("psnr", "ssim", "l1")
            }
    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_meta": checkpoint_meta,
        "diagnosis": "input-view rerender only; no held-out target cameras",
        "rows": rows,
        "aggregate": aggregate,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(aggregate, indent=2), flush=True)


if __name__ == "__main__":
    main()
