#!/usr/bin/env python3
"""Compare isolated-view and merged-view VGGT-G renders on one uCO3D scene."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"),
    str(VENDOR / "uco3d"),
    str(VENDOR),
    "/root/vggt",
    "/root/genvggt360/vendor",
]

from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from train_anisotropic_real_k import forward_real_k
from train_geodiff_vggt_stage1 import scene_gaussians
from train_visibility_complement_field import load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene", required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    args = parser.parse_args()
    hw = (518, 924)
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.protocol_dir)
    record = next(
        row for row in protocol["validation_scenes"]
        if row["sequence_name"] == args.scene
    )
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, [record], image_size=hw, load_teacher_gaussians=False
    )
    sample = adapter.load_sample(
        record, step=300001, condition_count=args.k, target_count=4,
        policy="distributed",
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, _, _ = load_model_and_field(model_args, config, device)
    prediction, _ = forward_real_k(model, sample["input"], device, dtype)
    extrinsics, intrinsics, bottom = prepare_cameras(prediction, hw, source_hw=hw)
    merged = scene_gaussians(prediction, sample["valid"])
    merged_rows, isolated_rows = [], []
    for index in range(args.k):
        target = sample["condition_gt"][index].to(device)
        mask = sample["condition_mask"][index].to(device)
        valid = sample["valid"][index].to(device)
        rgb, alpha = rasterize(
            merged, extrinsics[index], intrinsics[index], bottom, hw
        )
        merged_metric = view_metrics(rgb, alpha, target, mask, valid)
        valid_flat = valid.flatten()
        isolated = {
            key: value[0, index][valid_flat].float()
            for key, value in prediction["gaussians"].items()
            if torch.is_tensor(value) and value.ndim == 4
        }
        rgb, alpha = rasterize(
            isolated, extrinsics[index], intrinsics[index], bottom, hw
        )
        isolated_metric = view_metrics(rgb, alpha, target, mask, valid)
        frame = int(sample["condition_views"][index]["frame_number"])
        row = {
            "index": index,
            "frame": frame,
            "merged_psnr": merged_metric["psnr"],
            "isolated_psnr": isolated_metric["psnr"],
            "merged_ssim": merged_metric["ssim"],
            "isolated_ssim": isolated_metric["ssim"],
            "merged_object_psnr": merged_metric["object_psnr"],
            "isolated_object_psnr": isolated_metric["object_psnr"],
        }
        merged_rows.append(merged_metric)
        isolated_rows.append(isolated_metric)
        print(json.dumps(row), flush=True)
    def average(rows, key):
        return sum(float(row[key]) for row in rows) / len(rows)
    summary = {
        "scene": args.scene,
        "k": args.k,
        "merged_psnr": average(merged_rows, "psnr"),
        "isolated_psnr": average(isolated_rows, "psnr"),
        "merged_ssim": average(merged_rows, "ssim"),
        "isolated_ssim": average(isolated_rows, "ssim"),
        "merged_object_psnr": average(merged_rows, "object_psnr"),
        "isolated_object_psnr": average(isolated_rows, "object_psnr"),
    }
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
