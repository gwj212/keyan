#!/usr/bin/env python3
"""Render representative v7 Teacher-autoencoder predictions on validation cameras.

This is a read-only diagnostic.  It uses only the internal validation split and
never opens the sealed test split.  The panels compare the original RGB frame,
the foreground-masked target, the source Teacher splats and the decoded splats.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import torch
import torch.nn.functional as F


PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from train_teacher_hierarchical_surface_autoencoder import build_model
from train_teacher_latent_autoencoder import choose_records
from train_teacher_sparse_voxel_autoencoder import SH0, prepare_teacher
from uco3d import UCO3DDataset, render_splats
from uco3d.dataset_utils.data_types import GaussianSplats
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long-side", type=int, default=518)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def resize_chw(value: torch.Tensor, hw: tuple[int, int], mode: str) -> torch.Tensor:
    kwargs = {"mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs.update(align_corners=False, antialias=True)
    return F.interpolate(value[None].float(), hw, **kwargs)[0]


def to_image(value: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(value * 255.0 + 0.5, 0, 255).astype(np.uint8))


def panel(items: list[tuple[str, Image.Image]], path: Path) -> None:
    title_h = 42
    width = max(image.width for _, image in items)
    height = max(image.height for _, image in items)
    canvas = Image.new("RGB", (width * len(items), height + title_h), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(items):
        canvas.paste(image, (index * width, title_h))
        draw.text((index * width + 6, 10), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=95)


def exact_features(features: torch.Tensor, count: int) -> torch.Tensor:
    if features.shape[0] < count:
        repeats = (count + features.shape[0] - 1) // features.shape[0]
        return features.repeat(repeats, 1)[:count]
    if features.shape[0] > count:
        selection = torch.linspace(0, features.shape[0] - 1, count).round().long()
        return features[selection]
    return features


def decoded_splats(prediction, teacher, radius, center) -> GaussianSplats:
    count = int(
        prediction["predicted_count"][0]
        .round()
        .clamp(32, prediction["occupancy_logits"].shape[1])
    )
    selected = torch.topk(prediction["occupancy_logits"][0].float(), count).indices
    probability = prediction["opacity"][0, selected].float().clamp(1e-5, 1 - 1e-5)
    means = prediction["xyz"][0, selected].float().cpu() * radius + center
    scales = prediction["log_scale"][0, selected].float().cpu() + torch.log(radius)
    sh0 = (prediction["rgb"][0, selected].float().cpu() - 0.5) / SH0
    quats = F.normalize(prediction["quaternion"][0, selected].float().cpu(), dim=-1)
    opacities = torch.logit(probability.cpu())
    return GaussianSplats(
        means=means,
        sh0=sh0,
        opacities=opacities,
        scales=scales,
        quats=quats,
        shN=None,
        fg_mask=torch.ones((count, 1)),
    )


def masked_metrics(prediction, target, mask):
    active = mask.astype(bool)
    mse = float(np.mean(np.mean((prediction - target) ** 2, axis=2)[active]))
    l1 = float(np.mean(np.mean(np.abs(prediction - target), axis=2)[active]))
    _, ssim_map = structural_similarity(
        target, prediction, channel_axis=2, data_range=1.0, full=True
    )
    if ssim_map.ndim == 3:
        ssim_map = ssim_map.mean(axis=2)
    return {
        "psnr": float(-10.0 * math.log10(max(mse, 1e-12))),
        "ssim": float(ssim_map[active].mean()),
        "l1": l1,
        "pixels": int(active.sum()),
    }


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.run / "config.json").read_text())
    validation = json.loads((args.run / "paired_validation.json").read_text())
    checkpoint = torch.load(args.run / "last.pt", map_location="cpu", weights_only=False)
    rows = validation["rows"]
    ordered = sorted(rows, key=lambda row: row["occupancy_iou"])
    selected = {
        "worst": ordered[0],
        "median": ordered[len(ordered) // 2],
        "best": ordered[-1],
    }

    protocol = load_uco3d_protocol(args.protocol_dir)
    records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    record_by_scene = {record["sequence_name"]: record for record in records}
    chosen_records = [record_by_scene[row["scene"]] for row in selected.values()]
    builder = UCO3DFrameDataBuilder(
        dataset_root=str(args.uco3d_root),
        load_images=True,
        load_depths=False,
        load_depth_masks=False,
        load_masks=True,
        load_gaussian_splats=True,
        gaussian_splats_truncate_background=True,
        gaussian_splats_load_higher_order_harms=False,
        load_sparse_point_clouds=False,
        load_point_clouds=False,
        load_segmented_point_clouds=False,
        mask_images=False,
        box_crop=False,
        undistort_loaded_blobs=True,
        apply_alignment=True,
        gaussian_splat_cache_size=2,
    )
    dataset = UCO3DDataset(
        frame_data_builder=builder,
        sqlite_metadata_file=str(args.uco3d_root / "metadata.sqlite"),
        pick_sequences=tuple(record["sequence_name"] for record in chosen_records),
    )
    device = torch.device(args.device)
    model = build_model(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    report = {"test_split_accessed": False, "rows": []}
    for label, metric_row in selected.items():
        record = record_by_scene[metric_row["scene"]]
        frame_number = int(record["geometry_audit"]["selected_frame_numbers"][0])
        frame = dataset[record["sequence_name"], frame_number]
        splats = frame.sequence_gaussian_splats
        teacher = prepare_teacher(splats, int(config["teacher_points"]), torch.device("cpu"))
        features = exact_features(teacher["features"], int(config["teacher_points"]))
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(features[None].to(device))
        prediction_splats = decoded_splats(
            prediction, splats, teacher["radius"], teacher["center"]
        )

        source_h, source_w = frame.image_rgb.shape[-2:]
        scale = float(args.long_side) / float(max(source_h, source_w))
        output_hw = (max(1, round(source_h * scale)), max(1, round(source_w * scale)))
        target_t = resize_chw(frame.image_rgb, output_hw, "bicubic").clamp(0, 1)
        object_t = resize_chw(frame.fg_probability, output_hw, "nearest")[0] >= 0.5
        valid_t = (
            torch.ones(output_hw, dtype=torch.bool)
            if frame.mask_crop is None
            else resize_chw(frame.mask_crop.float(), output_hw, "nearest")[0] >= 0.5
        )
        object_t &= valid_t
        teacher_render, teacher_alpha, _ = render_splats(
            cameras=frame.camera,
            splats=splats,
            render_size=output_hw,
            device=args.device,
            near_plane=0.01,
        )
        pred_render, pred_alpha, _ = render_splats(
            cameras=frame.camera,
            splats=prediction_splats,
            render_size=output_hw,
            device=args.device,
            near_plane=0.01,
        )
        target = target_t.permute(1, 2, 0).cpu().numpy()
        teacher_rgb = teacher_render[0, ..., :3].float().cpu().numpy()
        pred_rgb = pred_render[0, ..., :3].float().cpu().numpy()
        object_mask = object_t.cpu().numpy()
        valid = valid_t.cpu().numpy()
        object_rgb = np.repeat(object_mask[..., None], 3, axis=2)
        masked_target = target * object_rgb + (1.0 - object_rgb)
        error = np.abs(pred_rgb - target).mean(axis=2)
        error_rgb = np.stack((np.clip(error * 4, 0, 1), np.zeros_like(error), np.zeros_like(error)), axis=-1)
        metrics_teacher = masked_metrics(teacher_rgb, target, object_mask)
        metrics_prediction = masked_metrics(pred_rgb, target, object_mask)
        alpha_coverage = {
            "teacher_object": float((teacher_alpha[0, ..., 0].cpu().numpy()[object_mask] > 0.02).mean()),
            "prediction_object": float((pred_alpha[0, ..., 0].cpu().numpy()[object_mask] > 0.02).mean()),
            "prediction_outside_object": float((pred_alpha[0, ..., 0].cpu().numpy()[valid & ~object_mask] > 0.02).mean()),
        }
        filename = (
            f"{label}_{record['sequence_name']}_frame{frame_number:04d}_"
            f"pred_psnr{metrics_prediction['psnr']:.2f}_ssim{metrics_prediction['ssim']:.4f}.png"
        )
        panel(
            [
                ("Original RGB", to_image(target)),
                ("Object-masked GT", to_image(masked_target)),
                (f"Teacher render | PSNR {metrics_teacher['psnr']:.2f}", to_image(teacher_rgb)),
                (f"Decoded render | PSNR {metrics_prediction['psnr']:.2f}", to_image(pred_rgb)),
                ("Decoded absolute error x4", to_image(error_rgb)),
            ],
            args.output / filename,
        )
        report["rows"].append(
            {
                "label": label,
                "scene": record["sequence_name"],
                "frame": frame_number,
                "output_hw": list(output_hw),
                "structural_metrics": metric_row,
                "teacher_object_metrics": metrics_teacher,
                "decoded_object_metrics": metrics_prediction,
                "alpha_coverage": alpha_coverage,
                "image": filename,
            }
        )
        print(json.dumps(report["rows"][-1], ensure_ascii=False), flush=True)
    (args.output / "render_diagnostics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False)
    )


if __name__ == "__main__":
    main()
