#!/usr/bin/env python3
"""Evaluate every held-out target view with the official uCO3D object mask.

The frozen unified decoder and its paired anchor are evaluated on all protocol
views not selected as K condition inputs.  Input views retain full-valid-canvas
safety metrics.  The sealed test split is never loaded.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import lpips
import numpy as np
from PIL import Image, ImageDraw
from skimage.metrics import structural_similarity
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
    choose_records,
    gather_dense,
    render_metric_rows,
    resized_view_tensors,
    scale_intrinsics,
    select_dense_indices,
)
from train_unified_teacher_gaussian import clone_dictionary, concatenate, proportional_hw
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from unified_gaussian_decoder import (
    UnifiedGaussianAttributeDecoder,
    gather_compact_visible_patch_features,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--eval-output", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=10)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--save-comparisons", action="store_true")
    return parser.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n")
    temporary.replace(path)


def weighted_mean(value: np.ndarray, mask: np.ndarray) -> float:
    denominator = float(mask.sum())
    if denominator <= 0:
        return float("nan")
    return float((value * mask).sum() / denominator)


def target_metrics(
    rgb: torch.Tensor,
    alpha: torch.Tensor,
    target: torch.Tensor,
    object_mask: torch.Tensor,
    valid: torch.Tensor,
    perceptual,
) -> dict:
    base = view_metrics(rgb, alpha, target, object_mask, valid)
    prediction_np = rgb.detach().float().permute(1, 2, 0).cpu().numpy()
    target_np = target.detach().float().permute(1, 2, 0).cpu().numpy()
    object_np = (
        object_mask.detach().float().cpu().numpy()
        * valid.detach().float().cpu().numpy()
    ).clip(0.0, 1.0)
    _, ssim_full = structural_similarity(
        target_np, prediction_np, channel_axis=2, data_range=1.0, full=True
    )
    ssim_map = ssim_full.mean(axis=2) if ssim_full.ndim == 3 else ssim_full
    with torch.no_grad():
        lpips_map = perceptual(
            rgb[None].float() * 2.0 - 1.0,
            target[None].float() * 2.0 - 1.0,
        )
        lpips_map = F.interpolate(
            lpips_map,
            size=rgb.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0].cpu().numpy()
    alpha_np = alpha.detach().float().cpu().numpy()
    return {
        "full_psnr": float(base["psnr"]),
        "full_ssim": float(base["ssim"]),
        "full_l1": float(base["l1"]),
        "object_psnr": float(base["object_psnr"]),
        "object_ssim": weighted_mean(ssim_map, object_np),
        "object_lpips": weighted_mean(lpips_map, object_np),
        "object_l1": float(base["object_l1"]),
        "object_alpha": float(base["object_alpha"]),
        "object_hole_rate": weighted_mean((alpha_np < 0.01).astype(np.float32), object_np),
        "object_pixels": float(object_np.sum()),
    }


def image_from_chw(value: torch.Tensor, display_hw: tuple[int, int]) -> Image.Image:
    array = (
        value.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5
    ).astype(np.uint8)
    return Image.fromarray(array).resize(
        (display_hw[1], display_hw[0]), Image.Resampling.BICUBIC
    )


def image_from_mask(value: torch.Tensor, display_hw: tuple[int, int]) -> Image.Image:
    array = value.detach().float().clamp(0, 1).cpu().numpy()
    array = np.repeat(array[..., None], 3, axis=2)
    return Image.fromarray((array * 255.0 + 0.5).astype(np.uint8)).resize(
        (display_hw[1], display_hw[0]), Image.Resampling.NEAREST
    )


def save_panel(
    destination: Path,
    mask: torch.Tensor,
    target: torch.Tensor,
    anchor: torch.Tensor,
    unified: torch.Tensor,
    anchor_metrics: dict,
    unified_metrics: dict,
    display_hw: tuple[int, int],
) -> None:
    masked_target = target * mask[None]
    masked_anchor = anchor * mask[None]
    masked_unified = unified * mask[None]
    error = (masked_unified - masked_target).abs().mean(0)
    error_rgb = torch.stack((error.mul(4).clamp(0, 1), error.sqrt().mul(0.35), torch.zeros_like(error)))
    items = [
        ("Object mask", image_from_mask(mask, display_hw)),
        ("Masked GT", image_from_chw(masked_target, display_hw)),
        (f"Anchor {anchor_metrics['object_psnr']:.2f}dB", image_from_chw(masked_anchor, display_hw)),
        (f"Unified {unified_metrics['object_psnr']:.2f}dB", image_from_chw(masked_unified, display_hw)),
        ("Unified error", image_from_chw(error_rgb, display_hw)),
    ]
    title_height = 32
    width = max(image.width for _, image in items)
    height = max(image.height for _, image in items)
    canvas = Image.new("RGB", (len(items) * width, height + title_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, image) in enumerate(items):
        canvas.paste(image, (index * width, title_height))
        draw.text((index * width + 5, 8), title, fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=92)


def mean(rows: list[dict], key: str) -> float:
    values = [float(row[key]) for row in rows if math.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else float("nan")


def aggregate(rows: list[dict]) -> dict:
    result = {}
    metric_names = (
        "object_psnr", "object_ssim", "object_lpips", "object_l1",
        "object_alpha", "object_hole_rate", "full_psnr", "full_ssim", "full_l1",
    )
    for k in sorted({int(row["k"]) for row in rows}):
        selected = [row for row in rows if int(row["k"]) == k]
        payload = {"target_views": len(selected), "scenes": len({r["scene"] for r in selected})}
        for role in ("anchor", "unified"):
            for metric in metric_names:
                payload[f"{role}_{metric}"] = mean(
                    [row[role] for row in selected], metric
                )
        for metric in metric_names:
            payload[f"delta_{metric}"] = (
                payload[f"unified_{metric}"] - payload[f"anchor_{metric}"]
            )
        deltas = [
            float(row["unified"]["object_psnr"] - row["anchor"]["object_psnr"])
            for row in selected
        ]
        payload["object_psnr_improvement_rate"] = float(np.mean(np.asarray(deltas) > 0))
        payload["object_psnr_delta_median"] = float(np.median(deltas))
        payload["object_psnr_delta_p10"] = float(np.quantile(deltas, 0.10))
        payload["object_psnr_delta_p90"] = float(np.quantile(deltas, 0.90))
        result[f"k{k}"] = payload
    return result


def main() -> None:
    args = parse_args()
    config = json.loads((args.model_output / "config.json").read_text())
    checkpoint = torch.load(args.model_output / "last.pt", map_location="cpu")
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed test split guard is not active")
    records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    records = records[: max(1, min(args.max_scenes, len(records)))]
    args.eval_output.mkdir(parents=True, exist_ok=True)
    write_json(args.eval_output / "config.json", {
        "source_model": str(args.model_output),
        "checkpoint_step": int(checkpoint["step"]),
        "validation_scenes": [record["sequence_name"] for record in records],
        "condition_counts": args.condition_counts,
        "target_protocol": "all selected protocol views not used as condition inputs",
        "target_primary_region": "official_uco3d_object_mask_x_valid_canvas",
        "test_split_accessed": False,
    })

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.initial_field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, _ = load_model_and_field(model_args, config, device)
    field.requires_grad_(False).eval()
    decoder = UnifiedGaussianAttributeDecoder(
        visible_token_dim=2048,
        missing_feature_dim=int(config["query_dim"]),
        hidden_dim=int(config.get("unified_hidden_dim", 192)),
    ).to(device)
    decoder.load_state_dict(checkpoint["unified_decoder"])
    decoder.eval()
    perceptual = lpips.LPIPS(net="alex", spatial=True).to(device).eval()
    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        records,
        image_size=int(config["long_side"]),
        load_teacher_gaussians=False,
        preprocess_mode="vggt_long_side_crop",
        long_side=int(config["long_side"]),
        patch_size=int(config.get("patch_size", 14)),
        minimum_short_side=int(config.get("minimum_short_side", 168)),
    )

    rows: list[dict] = []
    input_rows: list[dict] = []
    target_total = sum(
        len(record["geometry_audit"]["selected_frame_numbers"]) - int(k)
        for record in records for k in args.condition_counts
    )
    target_done = 0
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for scene_index, record in enumerate(records):
        total_views = len(record["geometry_audit"]["selected_frame_numbers"])
        for k in args.condition_counts:
            k = int(k)
            step = 300000 + scene_index
            sample = adapter.load_sample(
                record,
                step=step,
                condition_count=k,
                target_count=total_views - k,
                policy="distributed" if (step // max(k, 1)) % 2 == 0 else "clustered",
            )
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
                visible_anchor = clone_dictionary(gather_dense(prediction, selections))
                missing_anchor = clone_dictionary(completion)
                visible_features, visible_feature_index = gather_compact_visible_patch_features(
                    tokens, selections, source_hw, patch_size=int(config.get("patch_size", 14))
                )
                unified, _, _ = decoder(
                    visible_anchor, visible_features,
                    missing_anchor, missing_anchor["_decoder_features"],
                    frame.centre, frame.radius,
                    visible_feature_index=visible_feature_index,
                )
                anchor = concatenate(visible_anchor, missing_anchor)

                condition_extrinsics, condition_intrinsics, condition_bottom = prepare_cameras(
                    prediction, render_hw, source_hw=source_hw
                )
                _, anchor_inputs = render_metric_rows(
                    anchor, condition_extrinsics, condition_intrinsics, condition_bottom,
                    sample["condition_gt"], sample["condition_mask"], sample["valid"],
                    render_hw, list(range(k)),
                )
                _, unified_inputs = render_metric_rows(
                    unified, condition_extrinsics, condition_intrinsics, condition_bottom,
                    sample["condition_gt"], sample["condition_mask"], sample["valid"],
                    render_hw, list(range(k)),
                )
                input_rows.append({
                    "scene": record["sequence_name"],
                    "k": k,
                    "anchor_full_psnr": float(np.mean([x["psnr"] for x in anchor_inputs])),
                    "unified_full_psnr": float(np.mean([x["psnr"] for x in unified_inputs])),
                    "anchor_object_psnr": float(np.mean([x["object_psnr"] for x in anchor_inputs])),
                    "unified_object_psnr": float(np.mean([x["object_psnr"] for x in unified_inputs])),
                })

                target_extrinsics, target_intrinsics, alignment = align_dataset_cameras(
                    prediction, sample, frame, device,
                    mode=str(config.get("camera_alignment_mode", "hybrid_condition_sim3")),
                )
                target_intrinsics = scale_intrinsics(target_intrinsics, source_hw, render_hw)
                bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
                targets, masks, valids = resized_view_tensors(
                    sample["target_gt"], sample["target_mask"], sample["target_valid"],
                    render_hw, device,
                )
                for target_index, view in enumerate(sample["target_views"]):
                    anchor_rgb, anchor_alpha = rasterize(
                        anchor, target_extrinsics[target_index], target_intrinsics[target_index],
                        bottom, render_hw,
                    )
                    unified_rgb, unified_alpha = rasterize(
                        unified, target_extrinsics[target_index], target_intrinsics[target_index],
                        bottom, render_hw,
                    )
                    anchor_metric = target_metrics(
                        anchor_rgb, anchor_alpha, targets[target_index], masks[target_index],
                        valids[target_index], perceptual,
                    )
                    unified_metric = target_metrics(
                        unified_rgb, unified_alpha, targets[target_index], masks[target_index],
                        valids[target_index], perceptual,
                    )
                    row = {
                        "scene": record["sequence_name"],
                        "k": k,
                        "target_index": target_index,
                        "target_frame": int(view["frame_number"]),
                        "input_hw": list(source_hw),
                        "render_hw": list(render_hw),
                        "anchor": anchor_metric,
                        "unified": unified_metric,
                        "object_psnr_delta": float(
                            unified_metric["object_psnr"] - anchor_metric["object_psnr"]
                        ),
                        "alignment_centre_error": float(
                            alignment.get("condition_centre_alignment_error", float("nan"))
                        ),
                        "alignment_rotation_deg": float(
                            alignment.get("condition_rotation_alignment_deg", float("nan"))
                        ),
                    }
                    if args.save_comparisons:
                        filename = (
                            f"target_{target_index:02d}_frame{int(view['frame_number']):04d}_"
                            f"anchor{anchor_metric['object_psnr']:.2f}_"
                            f"unified{unified_metric['object_psnr']:.2f}_"
                            f"ssim{unified_metric['object_ssim']:.4f}_"
                            f"lpips{unified_metric['object_lpips']:.4f}.png"
                        )
                        destination = (
                            args.eval_output / "comparisons" / record["sequence_name"]
                            / f"k{k}" / filename
                        )
                        save_panel(
                            destination,
                            (masks[target_index] * valids[target_index]).clamp(0, 1),
                            targets[target_index], anchor_rgb, unified_rgb,
                            anchor_metric, unified_metric, source_hw,
                        )
                        row["comparison"] = str(destination.relative_to(args.eval_output))
                    rows.append(row)
                    target_done += 1
                    print(
                        f"[eval {target_done}/{target_total}] "
                        f"scene={row['scene']} K={k} target_frame={row['target_frame']} "
                        f"object_PSNR={anchor_metric['object_psnr']:.3f}->"
                        f"{unified_metric['object_psnr']:.3f} "
                        f"SSIM={unified_metric['object_ssim']:.4f} "
                        f"LPIPS={unified_metric['object_lpips']:.4f} "
                        f"L1={unified_metric['object_l1']:.4f}",
                        flush=True,
                    )
            write_json(args.eval_output / "rows.partial.json", rows)
            write_json(args.eval_output / "input_rows.partial.json", input_rows)
            torch.cuda.empty_cache()

    aggregate_payload = aggregate(rows)
    input_aggregate = {}
    for k in sorted({int(row["k"]) for row in input_rows}):
        selected = [row for row in input_rows if int(row["k"]) == k]
        payload = {}
        for key in (
            "anchor_full_psnr", "unified_full_psnr",
            "anchor_object_psnr", "unified_object_psnr",
        ):
            payload[key] = mean(selected, key)
        payload["full_psnr_delta"] = payload["unified_full_psnr"] - payload["anchor_full_psnr"]
        payload["object_psnr_delta"] = payload["unified_object_psnr"] - payload["anchor_object_psnr"]
        input_aggregate[f"k{k}"] = payload
    summary = {
        "stage": "all_internal_target_views_object_masked_evaluation",
        "completed": True,
        "source_checkpoint_step": int(checkpoint["step"]),
        "scenes": len(records),
        "target_rows": len(rows),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "target_object_aggregate": aggregate_payload,
        "input_safety_aggregate": input_aggregate,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
    }
    write_json(args.eval_output / "rows.json", rows)
    write_json(args.eval_output / "input_rows.json", input_rows)
    write_json(args.eval_output / "summary.json", summary)
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
