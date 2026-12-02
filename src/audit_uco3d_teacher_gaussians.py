#!/usr/bin/env python3
"""Render-audit official uCO3D Gaussian teachers on non-blind splits only."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path

import cv2
import lpips
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity

from uco3d import UCO3DDataset, render_splats
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sequences-per-split", type=int, default=3)
    parser.add_argument("--views", type=int, default=20)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--foreground-only",
        action="store_true",
        help="Load only the official foreground Gaussian subset and audit alpha/mask alignment.",
    )
    return parser.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_records(protocol_dir: Path, split: str) -> list[dict]:
    payload = json.loads((protocol_dir / f"protocol_{split}.json").read_text())
    if payload.get("split") != split or payload.get("sealed", False):
        raise ValueError(f"Refusing unexpected or sealed split: {split}")
    return payload["records"]


def representative_records(records: list[dict], count: int) -> list[dict]:
    """Deterministically cover low/median/high foreground ratios."""
    ordered = sorted(
        records,
        key=lambda item: (
            item["geometry_audit"]["foreground_ratio_median"],
            item["sequence_name"],
        ),
    )
    if count == 1:
        positions = [0.5]
    else:
        positions = np.linspace(0.15, 0.85, count)
    selected = []
    used_categories = set()
    for position in positions:
        target = int(round(position * (len(ordered) - 1)))
        candidates = sorted(
            range(len(ordered)),
            key=lambda index: (
                abs(index - target),
                ordered[index]["category"] in used_categories,
                ordered[index]["sequence_name"],
            ),
        )
        record = next(ordered[index] for index in candidates if ordered[index] not in selected)
        selected.append(record)
        used_categories.add(record["category"])
    return selected


def masked_mean(values: np.ndarray, mask: np.ndarray) -> float:
    active = mask.astype(bool)
    if active.sum() == 0:
        return float("nan")
    return float(values[active].mean())


def region_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    ssim_map: np.ndarray,
    lpips_map: np.ndarray,
) -> dict:
    error = prediction - target
    squared = np.mean(error * error, axis=2)
    absolute = np.mean(np.abs(error), axis=2)
    mse = masked_mean(squared, mask)
    return {
        "psnr": float(-10.0 * math.log10(max(mse, 1e-12))),
        "ssim": masked_mean(ssim_map, mask),
        "lpips": masked_mean(lpips_map, mask),
        "l1": masked_mean(absolute, mask),
        "pixels": int(mask.astype(bool).sum()),
    }


def make_panel(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]],
) -> Image.Image:
    panels = []
    for target, prediction, absolute, valid, frame_number in rows:
        invalid = ~valid.astype(bool)
        target = target.copy()
        prediction = prediction.copy()
        target[invalid] = 0.35
        prediction[invalid] = 0.35
        target_u8 = np.clip(target * 255.0, 0, 255).astype(np.uint8)
        prediction_u8 = np.clip(prediction * 255.0, 0, 255).astype(np.uint8)
        error = np.clip(absolute.mean(axis=2) / 0.5, 0.0, 1.0)
        heat = cv2.applyColorMap((error * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB)
        heat[invalid] = (89, 89, 89)
        row = np.concatenate([target_u8, prediction_u8, heat], axis=1)
        header = np.zeros((20, row.shape[1], 3), dtype=np.uint8)
        row = np.concatenate([header, row], axis=0)
        image = Image.fromarray(row)
        draw = ImageDraw.Draw(image)
        draw.text((3, 2), f"valid GT | teacher render | valid abs error   frame={frame_number}", fill="white")
        panels.append(np.asarray(image))
    return Image.fromarray(np.concatenate(panels, axis=0))


def make_alignment_panel(
    rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]],
) -> Image.Image:
    panels = []
    for target, alpha, mask, frame_number in rows:
        target_u8 = np.clip(target * 255.0, 0, 255).astype(np.uint8)
        alpha_u8 = np.repeat(
            np.clip(alpha[..., None] * 255.0, 0, 255).astype(np.uint8), 3, axis=2
        )
        mask_u8 = np.repeat((mask[..., None] * 255).astype(np.uint8), 3, axis=2)
        mismatch = np.zeros_like(target_u8)
        mismatch[(alpha >= 0.5) & mask] = (255, 255, 255)
        mismatch[(alpha >= 0.5) & ~mask] = (255, 64, 64)
        mismatch[(alpha < 0.5) & mask] = (64, 128, 255)
        row = np.concatenate([target_u8, alpha_u8, mask_u8, mismatch], axis=1)
        image = Image.fromarray(row)
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 410, 17), fill=(0, 0, 0))
        draw.text(
            (3, 2),
            f"RGB | teacher alpha | GT mask | overlap/error   frame={frame_number}",
            fill="white",
        )
        panels.append(np.asarray(image))
    return Image.fromarray(np.concatenate(panels, axis=0))


def alpha_mask_metrics(alpha: np.ndarray, mask: np.ndarray, valid: np.ndarray) -> dict:
    valid = valid.astype(bool)
    prediction = (alpha >= 0.5) & valid
    target = mask.astype(bool) & valid
    intersection = int(np.logical_and(prediction, target).sum())
    union = int(np.logical_or(prediction, target).sum())
    predicted_pixels = int(prediction.sum())
    target_pixels = int(target.sum())
    soft_intersection = float(np.minimum(alpha, target.astype(np.float32)).sum())
    soft_union = float(np.maximum(alpha, target.astype(np.float32)).sum())

    centroid_error = float("nan")
    if predicted_pixels > 0 and target_pixels > 0:
        predicted_yx = np.argwhere(prediction).mean(axis=0)
        target_yx = np.argwhere(target).mean(axis=0)
        diagonal = math.sqrt(mask.shape[0] ** 2 + mask.shape[1] ** 2)
        centroid_error = float(np.linalg.norm(predicted_yx - target_yx) / diagonal)

    return {
        "mask_iou": float(intersection / max(union, 1)),
        "mask_precision": float(intersection / max(predicted_pixels, 1)),
        "mask_recall": float(intersection / max(target_pixels, 1)),
        "soft_mask_iou": float(soft_intersection / max(soft_union, 1e-12)),
        "centroid_error_normalized": centroid_error,
        "predicted_foreground_fraction": float(predicted_pixels / max(valid.sum(), 1)),
        "target_foreground_fraction": float(target_pixels / max(valid.sum(), 1)),
    }


def aggregate(values: list[dict]) -> dict:
    output = {}
    for region in ("full", "object", "background"):
        output[region] = {}
        for metric in ("psnr", "ssim", "lpips", "l1"):
            samples = [item[region][metric] for item in values]
            samples = [value for value in samples if math.isfinite(value)]
            output[region][metric] = {
                "mean": statistics.fmean(samples),
                "median": statistics.median(samples),
                "min": min(samples),
                "max": max(samples),
            }
    for metric in (
        "alpha_coverage",
        "hole_fraction",
        "object_hole_fraction",
        "background_hole_fraction",
        "mask_iou",
        "mask_precision",
        "mask_recall",
        "soft_mask_iou",
        "centroid_error_normalized",
        "predicted_foreground_fraction",
        "target_foreground_fraction",
    ):
        samples = [item[metric] for item in values if math.isfinite(item[metric])]
        output[metric] = {
            "mean": statistics.fmean(samples),
            "median": statistics.median(samples),
            "min": min(samples),
            "max": max(samples),
        }
    output["empty_view_rate"] = statistics.fmean(
        float(item["empty_view"]) for item in values
    )
    return output


def main() -> None:
    args = parse_args()
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the Gaussian teacher audit")

    selected_by_split = {
        split: representative_records(
            load_records(args.protocol_dir, split), args.sequences_per_split
        )
        for split in ("train", "validation")
    }
    records = [record for values in selected_by_split.values() for record in values]
    sequence_names = tuple(record["sequence_name"] for record in records)

    builder = UCO3DFrameDataBuilder(
        dataset_root=str(args.data_root),
        load_images=True,
        load_depths=False,
        load_depth_masks=False,
        load_masks=True,
        load_gaussian_splats=True,
        gaussian_splats_truncate_background=args.foreground_only,
        gaussian_splats_load_higher_order_harms=True,
        load_sparse_point_clouds=False,
        load_point_clouds=False,
        load_segmented_point_clouds=False,
        mask_images=False,
        box_crop=False,
        image_height=args.resolution,
        image_width=args.resolution,
        undistort_loaded_blobs=True,
        apply_alignment=True,
        gaussian_splat_cache_size=len(sequence_names),
    )
    dataset = UCO3DDataset(
        frame_data_builder=builder,
        sqlite_metadata_file=str(args.data_root / "metadata.sqlite"),
        pick_sequences=sequence_names,
    )

    perceptual = lpips.LPIPS(net="alex", spatial=True).to(args.device).eval()
    frame_results = []
    sequence_results = []
    args.output_dir.mkdir(parents=True, exist_ok=True)

    with torch.inference_mode():
        for split, split_records in selected_by_split.items():
            for record in split_records:
                sequence_name = record["sequence_name"]
                frame_numbers = record["geometry_audit"]["selected_frame_numbers"][
                    : args.views
                ]
                sequence_frames = []
                visual_rows = []
                alignment_rows = []
                foreground_gaussian_ratio = None
                for view_index, frame_number in enumerate(frame_numbers):
                    frame = dataset[sequence_name, int(frame_number)]
                    splats = frame.sequence_gaussian_splats
                    if splats is None or splats.fg_mask is None:
                        raise RuntimeError(f"Missing teacher Gaussian foreground mask: {sequence_name}")
                    if foreground_gaussian_ratio is None:
                        foreground_gaussian_ratio = float(splats.fg_mask.float().mean())
                    rendered, alpha, _ = render_splats(
                        cameras=frame.camera,
                        splats=splats,
                        render_size=(args.resolution, args.resolution),
                        device=args.device,
                        near_plane=0.01,
                    )
                    target_t = frame.image_rgb[None].to(args.device)
                    prediction_t = rendered.permute(0, 3, 1, 2).clamp(0.0, 1.0)
                    lpips_t = perceptual(prediction_t * 2.0 - 1.0, target_t * 2.0 - 1.0)
                    lpips_t = F.interpolate(
                        lpips_t,
                        size=(args.resolution, args.resolution),
                        mode="bilinear",
                        align_corners=False,
                    )

                    target = target_t[0].permute(1, 2, 0).cpu().numpy()
                    prediction = prediction_t[0].permute(1, 2, 0).cpu().numpy()
                    valid = frame.mask_crop[0].cpu().numpy() >= 0.5
                    mask = (frame.fg_probability[0].cpu().numpy() >= 0.5) & valid
                    background = valid & ~mask
                    alpha_np = alpha[0].detach().cpu().numpy().squeeze()
                    lpips_map = lpips_t[0, 0].detach().cpu().numpy()
                    _, ssim_full = structural_similarity(
                        target,
                        prediction,
                        channel_axis=2,
                        data_range=1.0,
                        full=True,
                    )
                    ssim_map = ssim_full.mean(axis=2) if ssim_full.ndim == 3 else ssim_full
                    all_pixels = valid
                    result = {
                        "split": split,
                        "sequence_name": sequence_name,
                        "category": record["category"],
                        "super_category": record["super_category"],
                        "frame_number": int(frame_number),
                        "view_index": view_index,
                        "full": region_metrics(
                            prediction, target, all_pixels, ssim_map, lpips_map
                        ),
                        "object": region_metrics(
                            prediction, target, mask, ssim_map, lpips_map
                        ),
                        "background": region_metrics(
                            prediction, target, background, ssim_map, lpips_map
                        ),
                        "alpha_coverage": masked_mean(alpha_np >= 0.01, valid),
                        "hole_fraction": masked_mean(alpha_np < 0.01, valid),
                        "object_hole_fraction": masked_mean(alpha_np < 0.01, mask),
                        "background_hole_fraction": masked_mean(
                            alpha_np < 0.01, background
                        ),
                        "empty_view": bool(masked_mean(alpha_np, valid) < 0.01),
                        **alpha_mask_metrics(alpha_np, mask, valid),
                    }
                    frame_results.append(result)
                    sequence_frames.append(result)
                    if view_index in {0, 5, 10, 15}:
                        visual_rows.append(
                            (
                                target,
                                prediction,
                                np.abs(prediction - target),
                                valid,
                                int(frame_number),
                            )
                        )
                        alignment_rows.append(
                            (target, alpha_np, mask, int(frame_number))
                        )

                panel_path = args.output_dir / f"{split}_{sequence_name}_comparison.png"
                make_panel(visual_rows).save(panel_path)
                alignment_path = args.output_dir / f"{split}_{sequence_name}_alignment.png"
                make_alignment_panel(alignment_rows).save(alignment_path)
                sequence_results.append(
                    {
                        "split": split,
                        "sequence_name": sequence_name,
                        "category": record["category"],
                        "super_category": record["super_category"],
                        "foreground_ratio_median": record["geometry_audit"][
                            "foreground_ratio_median"
                        ],
                        "foreground_gaussian_ratio": foreground_gaussian_ratio,
                        "views": len(sequence_frames),
                        "metrics": aggregate(sequence_frames),
                        "comparison": panel_path.name,
                        "alignment": alignment_path.name,
                    }
                )
                print(
                    json.dumps(
                        {
                            "split": split,
                            "sequence": sequence_name,
                            "full_psnr": sequence_results[-1]["metrics"]["full"][
                                "psnr"
                            ]["mean"],
                            "object_psnr": sequence_results[-1]["metrics"]["object"][
                                "psnr"
                            ]["mean"],
                            "background_psnr": sequence_results[-1]["metrics"][
                                "background"
                            ]["psnr"]["mean"],
                            "empty_view_rate": sequence_results[-1]["metrics"][
                                "empty_view_rate"
                            ],
                            "mask_iou": sequence_results[-1]["metrics"]["mask_iou"][
                                "mean"
                            ],
                        }
                    ),
                    flush=True,
                )

    summary = {
        "protocol": "uco3d_vggt360_v1",
        "teacher": "official_uco3d_frozen_gaussian_pseudo_gt",
        "gaussian_splats_truncate_background": args.foreground_only,
        "blind_split_accessed": False,
        "selection": "metadata-only foreground-ratio stratification",
        "resolution": args.resolution,
        "views_per_sequence": args.views,
        "sequences": sequence_results,
        "aggregate": {
            split: aggregate([item for item in frame_results if item["split"] == split])
            for split in ("train", "validation")
        },
        "all_nonblind": aggregate(frame_results),
    }
    write_json(args.output_dir / "teacher_audit_frames.json", frame_results)
    write_json(args.output_dir / "teacher_audit_summary.json", summary)
    print(json.dumps(summary["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
