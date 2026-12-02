#!/usr/bin/env python3
"""Render and export an installed uCO3D full-scene Gaussian Teacher."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
import torch
import torch.nn.functional as F

from uco3d import UCO3DDataset, render_splats
from uco3d.dataset_utils.gauss3d_utils import save_gsplat_ply
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--frames", type=int, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--long-side", type=int, default=924)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--export-ply", action="store_true")
    return parser.parse_args()


def resize_chw(value: torch.Tensor, hw: tuple[int, int], mode: str) -> torch.Tensor:
    kwargs = {"mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs.update(align_corners=False, antialias=True)
    return F.interpolate(value[None].float(), hw, **kwargs)[0]


def to_image(value: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(value * 255.0 + 0.5, 0, 255).astype(np.uint8))


def labelled_panel(items: list[tuple[str, Image.Image]], path: Path) -> None:
    title = 34
    width = max(image.width for _, image in items)
    height = max(image.height for _, image in items)
    canvas = Image.new("RGB", (width * len(items), height + title), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (label, image) in enumerate(items):
        canvas.paste(image, (index * width, title))
        draw.text((index * width + 6, 9), label, fill="black")
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path, quality=95)


def subset_splats(splats, keep: torch.Tensor):
    payload = dataclasses.asdict(splats)
    for key, value in payload.items():
        if torch.is_tensor(value):
            payload[key] = value[keep]
    return type(splats)(**payload)


def masked_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    ssim_map: np.ndarray,
) -> dict:
    active = mask.astype(bool)
    if not active.any():
        return {"psnr": None, "ssim": None, "l1": None, "pixels": 0}
    error = prediction - target
    mse = float(np.mean(np.mean(error * error, axis=2)[active]))
    l1 = float(np.mean(np.mean(np.abs(error), axis=2)[active]))
    return {
        "psnr": float(-10.0 * math.log10(max(mse, 1e-12))),
        "ssim": float(ssim_map[active].mean()),
        "l1": l1,
        "pixels": int(active.sum()),
    }


def main() -> None:
    args = parse_args()
    builder = UCO3DFrameDataBuilder(
        dataset_root=str(args.data_root),
        load_images=True,
        load_depths=False,
        load_depth_masks=False,
        load_masks=True,
        load_gaussian_splats=True,
        gaussian_splats_truncate_background=False,
        gaussian_splats_load_higher_order_harms=True,
        load_sparse_point_clouds=False,
        load_point_clouds=False,
        load_segmented_point_clouds=False,
        mask_images=False,
        box_crop=False,
        undistort_loaded_blobs=True,
        apply_alignment=True,
        gaussian_splat_cache_size=1,
    )
    dataset = UCO3DDataset(
        frame_data_builder=builder,
        sqlite_metadata_file=str(args.data_root / "metadata.sqlite"),
        pick_sequences=(args.sequence,),
    )
    first = dataset[args.sequence, int(args.frames[0])]
    splats = first.sequence_gaussian_splats
    if splats is None or splats.fg_mask is None:
        raise RuntimeError("Missing full-scene Gaussian asset or fg_mask")
    foreground_keep = splats.fg_mask.reshape(-1) >= 0.5
    background_keep = ~foreground_keep
    args.output.mkdir(parents=True, exist_ok=True)
    if args.export_ply:
        save_gsplat_ply(splats, str(args.output / "teacher_full_scene.ply"))
        save_gsplat_ply(
            subset_splats(splats, foreground_keep),
            str(args.output / "teacher_foreground_only.ply"),
        )
        save_gsplat_ply(
            subset_splats(splats, background_keep),
            str(args.output / "teacher_background_only.ply"),
        )

    rows = []
    preview_rows = []
    for frame_number in args.frames:
        frame = dataset[args.sequence, int(frame_number)]
        source_h, source_w = frame.image_rgb.shape[-2:]
        scale = float(args.long_side) / float(max(source_h, source_w))
        output_hw = (max(1, round(source_h * scale)), max(1, round(source_w * scale)))
        target_t = resize_chw(frame.image_rgb, output_hw, "bicubic").clamp(0, 1)
        object_t = resize_chw(frame.fg_probability, output_hw, "nearest")[0].clamp(0, 1)
        if frame.mask_crop is None:
            valid_t = torch.ones(output_hw)
        else:
            valid_t = resize_chw(frame.mask_crop.float(), output_hw, "nearest")[0]
        rendered, alpha, _ = render_splats(
            cameras=frame.camera,
            splats=splats,
            render_size=output_hw,
            device=args.device,
            near_plane=0.01,
        )
        prediction = rendered[0, :, :, :3].detach().float().cpu().numpy()
        target = target_t.permute(1, 2, 0).cpu().numpy()
        alpha_np = alpha[0].detach().float().cpu().numpy().squeeze()
        valid = valid_t.cpu().numpy() >= 0.5
        object_mask = (object_t.cpu().numpy() >= 0.5) & valid
        background_mask = valid & ~object_mask
        _, ssim_full = structural_similarity(
            target, prediction, channel_axis=2, data_range=1.0, full=True
        )
        ssim_map = ssim_full.mean(axis=2) if ssim_full.ndim == 3 else ssim_full
        metrics = {
            "full": masked_metrics(prediction, target, valid, ssim_map),
            "object": masked_metrics(prediction, target, object_mask, ssim_map),
            "background": masked_metrics(prediction, target, background_mask, ssim_map),
            "alpha_coverage": float((alpha_np[valid] >= 0.01).mean()),
        }
        error = np.abs(prediction - target).mean(axis=2)
        error_rgb = np.stack((np.clip(error * 4.0, 0, 1), np.sqrt(np.clip(error * 2.0, 0, 1)) * 0.25, np.zeros_like(error)), axis=-1)
        mask_rgb = np.repeat(object_mask[..., None].astype(np.float32), 3, axis=2)
        alpha_rgb = np.repeat(alpha_np[..., None], 3, axis=2)
        valid_rgb = np.repeat(valid[..., None].astype(np.float32), 3, axis=2)
        display_target = target.copy()
        display_prediction = prediction.copy()
        display_error = error_rgb.copy()
        display_alpha = alpha_rgb.copy()
        display_target[~valid] = 0.35
        display_prediction[~valid] = 0.35
        display_error[~valid] = 0.35
        display_alpha[~valid] = 0.35
        full_path = args.output / f"frame{frame_number:04d}_gt_render_full.png"
        labelled_panel([
            ("GT | invalid canvas grey", to_image(display_target)),
            (f"Teacher render | {metrics['full']['psnr']:.2f}dB", to_image(display_prediction)),
            ("Absolute error x4", to_image(display_error)),
            ("Render alpha", to_image(display_alpha)),
            ("Valid canvas", to_image(valid_rgb)),
        ], full_path)
        object_path = args.output / f"frame{frame_number:04d}_object_masked.png"
        labelled_panel([
            ("Object mask", to_image(mask_rgb)),
            ("Masked GT", to_image(target * mask_rgb)),
            (f"Masked render | {metrics['object']['psnr']:.2f}dB", to_image(prediction * mask_rgb)),
            ("Masked error x4", to_image(error_rgb * mask_rgb)),
        ], object_path)
        background_rgb = np.repeat(background_mask[..., None].astype(np.float32), 3, axis=2)
        background_path = args.output / f"frame{frame_number:04d}_background_masked.png"
        labelled_panel([
            ("Background mask", to_image(background_rgb)),
            ("Background GT", to_image(target * background_rgb)),
            (f"Background render | {metrics['background']['psnr']:.2f}dB", to_image(prediction * background_rgb)),
            ("Background error x4", to_image(error_rgb * background_rgb)),
        ], background_path)
        rows.append({
            "frame": int(frame_number),
            "output_hw": list(output_hw),
            "metrics": metrics,
            "full_comparison": full_path.name,
            "object_comparison": object_path.name,
            "background_comparison": background_path.name,
        })
        preview_rows.append((f"GT frame {frame_number}", to_image(display_target)))
        preview_rows.append((f"Render frame {frame_number}", to_image(display_prediction)))
        print(
            f"[render] frame={frame_number} full={metrics['full']['psnr']:.3f} "
            f"object={metrics['object']['psnr']:.3f} "
            f"background={metrics['background']['psnr']:.3f}",
            flush=True,
        )

    # Keep the overview compact: two columns per view and one row per frame.
    cell_w = max(image.width for _, image in preview_rows)
    cell_h = max(image.height for _, image in preview_rows)
    title_h = 28
    overview = Image.new("RGB", (2 * cell_w, len(rows) * (cell_h + title_h)), "white")
    draw = ImageDraw.Draw(overview)
    for index, (label, image) in enumerate(preview_rows):
        row, column = divmod(index, 2)
        y = row * (cell_h + title_h)
        overview.paste(image, (column * cell_w, y + title_h))
        draw.text((column * cell_w + 5, y + 6), label, fill="black")
    overview.save(args.output / "overview_gt_vs_full_scene_teacher.png", quality=95)

    summary = {
        "sequence": args.sequence,
        "frames": [int(value) for value in args.frames],
        "gaussian_splats_truncate_background": False,
        "box_crop": False,
        "gaussian_count": int(len(splats)),
        "foreground_gaussian_count": int(foreground_keep.sum()),
        "background_gaussian_count": int(background_keep.sum()),
        "foreground_gaussian_ratio": float(foreground_keep.float().mean()),
        "rows": rows,
        "blind_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
