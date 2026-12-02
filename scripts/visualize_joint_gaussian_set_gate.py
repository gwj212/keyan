#!/usr/bin/env python3
"""Export internal-validation GT/baseline/joint panels for a joint-set gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_joint_gaussian_set_rectangular import (
    gather_dense, joint_decode, merge_joint, scale_intrinsics,
    select_dense_indices,
)
from train_visibility_complement_field import load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", nargs="+", required=True)
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--render-hw", type=int, nargs=2, default=(259, 462))
    return parser.parse_args()


def to_image(tensor):
    return (tensor.detach().permute(1, 2, 0).cpu().numpy().clip(0, 1) * 255).astype(np.uint8)


def save_panel(path, gt, baseline, joint, base_metric, joint_metric, label):
    body = np.concatenate((to_image(gt), to_image(baseline), to_image(joint)), axis=1)
    header = np.zeros((34, body.shape[1], 3), dtype=np.uint8)
    canvas = Image.fromarray(np.concatenate((header, body), axis=0))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (4, 3),
        f"GT | frozen visible+missing | joint corrected   {label}   "
        f"PSNR {base_metric['psnr']:.2f}->{joint_metric['psnr']:.2f}  "
        f"SSIM {base_metric['ssim']:.4f}->{joint_metric['ssim']:.4f}",
        fill="white",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def render_one(gs, extrinsic, intrinsic, bottom, target, mask, valid, render_hw):
    rgb, alpha = rasterize(gs, extrinsic, intrinsic, bottom, render_hw)
    metric = view_metrics(rgb, alpha, target, mask, valid)
    return rgb, {key: float(value) for key, value in metric.items() if key not in ("loss", "object_loss")}


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.protocol_dir)
    records_by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [records_by_name[name] for name in args.scenes]
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, records,
        image_size=tuple(config["input_hw"]), load_teacher_gaussians=False,
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a, initial_field=args.initial_field,
        resume_checkpoint=None, initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, _ = load_model_and_field(model_args, config, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    field.load_state_dict(checkpoint["field"])
    field.requires_grad_(False).eval()
    render_hw = tuple(args.render_hw)
    source_hw = tuple(config["input_hw"])
    rows = []
    for scene_index, record in enumerate(records):
        sample = adapter.load_sample(
            record, step=300000 + scene_index, condition_count=args.k,
            target_count=int(config["target_views"]), policy="distributed",
        )
        prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
        corrected, completion, frame, gauge, patch_depth = joint_decode(
            field, prediction, tokens, sample, config
        )
        selections = select_dense_indices(prediction, sample["valid"], int(config["base_budget_per_view"]))
        base = merge_joint(gather_dense(prediction, selections), completion)
        joint = merge_joint(gather_dense(corrected, selections), completion)

        condition_extrinsics, condition_intrinsics, bottom = prepare_cameras(
            prediction, render_hw, source_hw=source_hw
        )
        condition_gt = F.interpolate(
            sample["condition_gt"].float().to(device), render_hw,
            mode="bilinear", align_corners=False, antialias=True,
        )
        condition_mask = F.interpolate(
            sample["condition_mask"][:, None].float().to(device), render_hw,
            mode="nearest",
        )[:, 0]
        condition_valid = F.interpolate(
            sample["valid"][:, None].float().to(device), render_hw, mode="nearest"
        )[:, 0]
        slot = 0
        base_rgb, base_metric = render_one(
            base, condition_extrinsics[slot], condition_intrinsics[slot], bottom,
            condition_gt[slot], condition_mask[slot], condition_valid[slot], render_hw,
        )
        joint_rgb, joint_metric = render_one(
            joint, condition_extrinsics[slot], condition_intrinsics[slot], bottom,
            condition_gt[slot], condition_mask[slot], condition_valid[slot], render_hw,
        )
        condition_frame = int(sample["condition_views"][slot]["frame_number"])
        save_panel(
            args.output / f"{record['sequence_name']}_k{args.k}_input_frame{condition_frame:04d}.png",
            condition_gt[slot], base_rgb, joint_rgb, base_metric, joint_metric,
            f"input frame={condition_frame}",
        )

        target_extrinsics, target_intrinsics, _ = align_dataset_cameras(
            prediction, sample, frame, device,
            mode=str(config.get("camera_alignment_mode", "hybrid_condition_sim3")),
        )
        target_intrinsics = scale_intrinsics(target_intrinsics, source_hw, render_hw)
        target_bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
        target_gt = F.interpolate(
            sample["target_gt"].float().to(device), render_hw,
            mode="bilinear", align_corners=False, antialias=True,
        )
        target_mask = F.interpolate(
            sample["target_mask"][:, None].float().to(device), render_hw,
            mode="nearest",
        )[:, 0]
        target_valid = F.interpolate(
            sample["target_valid"][:, None].float().to(device), render_hw,
            mode="nearest",
        )[:, 0]
        slot = 0
        base_rgb, base_target_metric = render_one(
            base, target_extrinsics[slot], target_intrinsics[slot], target_bottom,
            target_gt[slot], target_mask[slot], target_valid[slot], render_hw,
        )
        joint_rgb, joint_target_metric = render_one(
            joint, target_extrinsics[slot], target_intrinsics[slot], target_bottom,
            target_gt[slot], target_mask[slot], target_valid[slot], render_hw,
        )
        target_frame = int(sample["target_views"][slot]["frame_number"])
        save_panel(
            args.output / f"{record['sequence_name']}_k{args.k}_target_frame{target_frame:04d}.png",
            target_gt[slot], base_rgb, joint_rgb,
            base_target_metric, joint_target_metric,
            f"held-out target frame={target_frame}",
        )
        row = {
            "scene": record["sequence_name"], "k": args.k,
            "condition_frame": condition_frame,
            "condition_base": base_metric, "condition_joint": joint_metric,
            "target_frame": target_frame,
            "target_base": base_target_metric, "target_joint": joint_target_metric,
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    (args.output / "visualization_metrics.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()

