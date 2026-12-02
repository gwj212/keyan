#!/usr/bin/env python3
"""Render qualitative panels for masked local Gaussian completion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from teacher_masked_local_surface_completion import TeacherMaskedLocalSurfaceCompletion
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset
from train_teacher_local_surface_autoencoder import rasterize
from train_teacher_masked_local_surface_completion import (
    build_cache, composite_prediction, move,
)
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=192)
    return parser.parse_args()


def teacher_prediction(grouped, mask):
    source = grouped[mask]
    mapping = {
        "xyz": (0, 3), "log_scale": (3, 6), "opacity": (6, 7),
        "rgb": (7, 10), "quaternion": (10, 14),
    }
    result = {}
    for name, (start, end) in mapping.items():
        value = source[..., start:end][None]
        result[f"{name}_grouped"] = value
        result[name] = value.reshape(1, -1, value.shape[-1])
    return result


def to_uint8(image):
    return (image.detach().cpu().clamp(0, 1).numpy() * 255 + 0.5).astype(np.uint8)


def save_panel(path, teacher, visible, completed, scene, k, metrics):
    rows = []
    for index in range(teacher.shape[0]):
        truth = to_uint8(teacher[index])
        shown = to_uint8(visible[index])
        prediction = to_uint8(completed[index])
        error = np.abs(teacher[index].detach().cpu().numpy() - completed[index].detach().cpu().numpy())
        error = np.clip(error.mean(-1, keepdims=True) * 5.0, 0, 1)
        heat = np.concatenate((error, np.zeros_like(error), np.zeros_like(error)), axis=-1)
        rows.append(np.concatenate((truth, shown, prediction, (heat * 255).astype(np.uint8)), axis=1))
    grid = np.concatenate(rows, axis=0)
    header = 34
    canvas = Image.new("RGB", (grid.shape[1], grid.shape[0] + header), "white")
    canvas.paste(Image.fromarray(grid), (0, header))
    draw = ImageDraw.Draw(canvas)
    width = teacher.shape[2]
    labels = ("Teacher complete", "Visible only", "Visible + completion", "5x RGB error")
    for column, label in enumerate(labels):
        draw.text((column * width + 6, 5), label, fill="black")
    draw.text((6, 20), f"{scene} K={k} RGB={metrics['rgb_l1']:.4f} IoU={metrics['soft_iou']:.4f}", fill="black")
    canvas.save(path, quality=95)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [by_name[name] for name in selected["validation"]]
    dataset = TeacherObjectDataset(
        args.uco3d_root, records, args.selection_run_dir / "frozen_protocol_subset_lists.json"
    )
    device = torch.device("cuda:0")
    cache = build_cache(dataset, records, int(config["groups"]), int(config["slots_per_group"]), device)
    model = TeacherMaskedLocalSurfaceCompletion(
        model_dim=int(config["model_dim"]), slots_per_group=int(config["slots_per_group"]),
        heads=int(config["heads"]), depth=int(config["depth"]),
    ).to(device).eval()
    model.load_state_dict(checkpoint["model"], strict=True)

    rows = []
    stored = {}
    with torch.no_grad():
        for record in records:
            name = record["sequence_name"]
            sample = move(cache[name], device)
            for k in (1, 2, 4, 8):
                visible_mask = cache[name]["visible_masks"][k].to(device)
                prediction = model(
                    sample["local_features"], sample["centers"], sample["radii"],
                    visible_mask[None], k,
                )
                composite = composite_prediction(prediction, sample["target_grouped"], visible_mask)
                visible_prediction = teacher_prediction(sample["target_grouped"], visible_mask)
                (teacher_rgb, teacher_alpha), (completed_rgb, completed_alpha) = rasterize(
                    composite, sample["target_full"], args.size
                )
                (_, _), (visible_rgb, visible_alpha) = rasterize(
                    visible_prediction, sample["target_full"], args.size
                )
                weight = teacher_alpha
                rgb_l1 = float(((teacher_rgb - completed_rgb).abs() * weight).sum() /
                               (3 * weight.sum().clamp_min(1e-6)))
                soft_iou = float(torch.minimum(teacher_alpha, completed_alpha).sum() /
                                 torch.maximum(teacher_alpha, completed_alpha).sum().clamp_min(1e-6))
                visible_rgb_l1 = float(((teacher_rgb - visible_rgb).abs() * weight).sum() /
                                       (3 * weight.sum().clamp_min(1e-6)))
                visible_soft_iou = float(torch.minimum(teacher_alpha, visible_alpha).sum() /
                                         torch.maximum(teacher_alpha, visible_alpha).sum().clamp_min(1e-6))
                row = {"scene": name, "K": k,
                       "visible_rgb_l1": visible_rgb_l1, "rgb_l1": rgb_l1,
                       "rgb_l1_delta": rgb_l1 - visible_rgb_l1,
                       "visible_soft_iou": visible_soft_iou, "soft_iou": soft_iou,
                       "soft_iou_delta": soft_iou - visible_soft_iou,
                       "visible_groups": int(visible_mask.sum())}
                rows.append(row)
                stored[(name, k)] = (teacher_rgb.cpu(), visible_rgb.cpu(), completed_rgb.cpu(), row)
            print(f"[eval {len(stored)}/{len(records)*4}] {name}", flush=True)

    chosen = []
    for k in (1, 2, 4, 8):
        subset = sorted((row for row in rows if row["K"] == k), key=lambda row: row["soft_iou"])
        for level, row in (("worst", subset[0]), ("median", subset[len(subset)//2]), ("best", subset[-1])):
            chosen.append((level, row))
    for level, row in chosen:
        teacher, visible, completed, metrics = stored[(row["scene"], row["K"])]
        filename = (f"{level}_K{row['K']}_{row['scene']}_rgb{row['rgb_l1']:.4f}_"
                    f"iou{row['soft_iou']:.4f}.jpg")
        save_panel(args.output / filename, teacher, visible, completed, row["scene"], row["K"], metrics)
    (args.output / "metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    aggregate = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in rows if row["K"] == k]
        aggregate[str(k)] = {
            key: float(np.mean([row[key] for row in subset]))
            for key in ("visible_rgb_l1", "rgb_l1", "rgb_l1_delta",
                        "visible_soft_iou", "soft_iou", "soft_iou_delta",
                        "visible_groups")
        }
    (args.output / "aggregate.json").write_text(json.dumps(aggregate, indent=2) + "\n")
    print(f"[complete] panels={len(chosen)} aggregate={json.dumps(aggregate)} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
