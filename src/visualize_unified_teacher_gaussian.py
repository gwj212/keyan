#!/usr/bin/env python3
"""Render internal-validation diagnostics for the unified Gaussian decoder.

This script never reads the sealed test split.  It reproduces the frozen
validation rows and writes panels that separate visible and missing Gaussian
contributions, so an apparent target-view gain cannot hide input corruption.
"""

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
sys.path[:0] = [
    str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_joint_gaussian_set_rectangular import (
    choose_records,
    gather_dense,
    resized_view_tensors,
    scale_intrinsics,
    select_dense_indices,
)
from train_unified_teacher_gaussian import (
    clone_dictionary,
    concatenate,
    proportional_hw,
    visible_surface_ownership_gate,
)
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from unified_gaussian_decoder import (
    GAUSSIAN_KEYS,
    UnifiedGaussianAttributeDecoder,
    gather_compact_visible_patch_features,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=10)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--sequence", action="append")
    parser.add_argument("--comparison-subdir", default="comparisons")
    return parser.parse_args()


def tensor_image(value: torch.Tensor, display_hw: tuple[int, int] | None = None) -> Image.Image:
    array = (value.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    image = Image.fromarray(array, mode="RGB")
    if display_hw is not None:
        image = image.resize((display_hw[1], display_hw[0]), Image.Resampling.BICUBIC)
    return image


def scalar_image(value: torch.Tensor, display_hw: tuple[int, int], heat=False) -> Image.Image:
    array = value.detach().float().clamp(0, 1).cpu().numpy()
    if heat:
        rgb = np.stack((array, np.sqrt(array) * 0.35, np.zeros_like(array)), axis=-1)
    else:
        rgb = np.repeat(array[..., None], 3, axis=-1)
    image = Image.fromarray((rgb * 255.0 + 0.5).astype(np.uint8), mode="RGB")
    return image.resize((display_hw[1], display_hw[0]), Image.Resampling.BILINEAR)


def panel(images: list[tuple[str, Image.Image]], destination: Path):
    title_height = 34
    width = max(image.width for _, image in images)
    height = max(image.height for _, image in images)
    canvas = Image.new("RGB", (width * len(images), height + title_height), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (title, image) in enumerate(images):
        x = index * width
        canvas.paste(image, (x, title_height))
        draw.text((x + 5, 9), title, fill="black")
    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination, quality=95)


def metric_payload(rgb, alpha, target, mask, valid):
    metric = view_metrics(rgb, alpha, target, mask, valid)
    return {
        key: float(value)
        for key, value in metric.items()
        if key not in ("loss", "object_loss", "object_dssim_loss")
    }


def main():
    args = parse_args()
    config = json.loads((args.output / "config.json").read_text())
    checkpoint = torch.load(args.output / "last.pt", map_location="cpu")
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed test split guard is not active")
    records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    if args.sequence is not None:
        requested = set(args.sequence)
        records = [
            record for record in protocol["validation_scenes"]
            if record["sequence_name"] in requested
        ]
        if not records:
            raise ValueError(
                f"sequences {sorted(requested)!r} are not in the internal validation split"
            )
    records = records[: max(1, min(args.max_scenes, len(records)))]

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

    comparison_root = args.output / args.comparison_subdir
    rows = []
    total = len(records) * len(args.condition_counts)
    completed = 0
    for scene_index, record in enumerate(records):
        for k in args.condition_counts:
            completed += 1
            step = 300000 + scene_index
            sample = adapter.load_sample(
                record,
                step=step,
                condition_count=int(k),
                target_count=int(config["target_views"]),
                policy="distributed" if (step // max(int(k), 1)) % 2 == 0 else "clustered",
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
                visible_residual_gate, ownership_metrics = visible_surface_ownership_gate(
                    prediction, sample, selections, config
                )
                unified, unified_missing, _ = decoder(
                    visible_anchor, visible_features,
                    missing_anchor, missing_anchor["_decoder_features"],
                    frame.centre, frame.radius,
                    visible_feature_index=visible_feature_index,
                    visible_residual_gate=visible_residual_gate,
                )
                anchor = concatenate(visible_anchor, missing_anchor)
                visible_count = int(visible_anchor["xyz"].shape[0])
                unified_visible = {key: unified[key][:visible_count] for key in GAUSSIAN_KEYS}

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
                anchor_rgb, anchor_alpha = rasterize(anchor, target_extrinsics[0], target_intrinsics[0], bottom, render_hw)
                unified_rgb, unified_alpha = rasterize(unified, target_extrinsics[0], target_intrinsics[0], bottom, render_hw)
                visible_rgb, visible_alpha = rasterize(unified_visible, target_extrinsics[0], target_intrinsics[0], bottom, render_hw)
                missing_rgb, missing_alpha = rasterize(unified_missing, target_extrinsics[0], target_intrinsics[0], bottom, render_hw)

            target = targets[0]
            anchor_metric = metric_payload(anchor_rgb, anchor_alpha, target, masks[0], valids[0])
            unified_metric = metric_payload(unified_rgb, unified_alpha, target, masks[0], valids[0])
            visible_metric = metric_payload(visible_rgb, visible_alpha, target, masks[0], valids[0])
            missing_metric = metric_payload(missing_rgb, missing_alpha, target, masks[0], valids[0])
            error = (unified_rgb - target).abs().mean(0)
            object_mask = (masks[0] * valids[0]).clamp(0.0, 1.0)
            masked_target = target * object_mask[None]
            masked_anchor = anchor_rgb * object_mask[None]
            masked_unified = unified_rgb * object_mask[None]
            masked_error = (masked_unified - masked_target).abs().mean(0)
            display_hw = source_hw
            scene = record["sequence_name"]
            destination = comparison_root / scene / f"k{k}"

            input_images = []
            for slot, image in enumerate(sample["input"]):
                input_images.append((f"Input {slot}", tensor_image(image)))
            panel(input_images, destination / "inputs.png")
            filename = (
                f"target_00_anchorpsnr{anchor_metric['psnr']:.2f}_"
                f"unifiedpsnr{unified_metric['psnr']:.2f}_"
                f"ssim{unified_metric['ssim']:.4f}.png"
            )
            panel([
                ("Target GT", tensor_image(target, display_hw)),
                (f"Anchor | {anchor_metric['psnr']:.2f}dB", tensor_image(anchor_rgb, display_hw)),
                (f"Unified | {unified_metric['psnr']:.2f}dB", tensor_image(unified_rgb, display_hw)),
                (f"Visible only | alpha {visible_metric['object_alpha']:.2f}", tensor_image(visible_rgb, display_hw)),
                (f"Missing only | alpha {missing_metric['object_alpha']:.2f}", tensor_image(missing_rgb, display_hw)),
                ("Unified absolute error", scalar_image(error, display_hw, heat=True)),
            ], destination / filename)
            object_filename = (
                f"target_00_objectmasked_anchorpsnr{anchor_metric['object_psnr']:.2f}_"
                f"unifiedpsnr{unified_metric['object_psnr']:.2f}_"
                f"l1{unified_metric['object_l1']:.4f}.png"
            )
            panel([
                ("Object mask", scalar_image(object_mask, display_hw)),
                ("Masked target GT", tensor_image(masked_target, display_hw)),
                (
                    f"Masked anchor | {anchor_metric['object_psnr']:.2f}dB",
                    tensor_image(masked_anchor, display_hw),
                ),
                (
                    f"Masked unified | {unified_metric['object_psnr']:.2f}dB",
                    tensor_image(masked_unified, display_hw),
                ),
                ("Masked absolute error", scalar_image(masked_error, display_hw, heat=True)),
            ], destination / object_filename)
            panel([
                ("Anchor alpha", scalar_image(anchor_alpha, display_hw)),
                ("Unified alpha", scalar_image(unified_alpha, display_hw)),
                ("Visible alpha", scalar_image(visible_alpha, display_hw)),
                ("Missing alpha", scalar_image(missing_alpha, display_hw)),
            ], destination / "alpha_decomposition.png")
            row = {
                "scene": scene,
                "k": int(k),
                "input_hw": list(source_hw),
                "render_hw": list(render_hw),
                "visible_gaussians": visible_count,
                "missing_gaussians": int(unified_missing["xyz"].shape[0]),
                "anchor": anchor_metric,
                "unified": unified_metric,
                "unified_visible_only": visible_metric,
                "unified_missing_only": missing_metric,
                "alignment": alignment,
                "surface_ownership": ownership_metrics,
                "comparison": str((destination / filename).relative_to(args.output)),
                "object_masked_comparison": str(
                    (destination / object_filename).relative_to(args.output)
                ),
            }
            rows.append(row)
            print(
                f"[visual {completed}/{total}] scene={scene} K={k} "
                f"anchor={anchor_metric['psnr']:.3f} unified={unified_metric['psnr']:.3f} "
                f"visible_alpha={visible_metric['object_alpha']:.3f} "
                f"missing_alpha={missing_metric['object_alpha']:.3f}",
                flush=True,
            )
            torch.cuda.empty_cache()

    manifest = {
        "protocol": "internal_validation_only_vggt_long_side518",
        "test_split_accessed": False,
        "checkpoint_step": int(checkpoint["step"]),
        "rows": rows,
    }
    (comparison_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[complete] wrote {len(rows)} comparison groups to {comparison_root}", flush=True)


if __name__ == "__main__":
    main()
