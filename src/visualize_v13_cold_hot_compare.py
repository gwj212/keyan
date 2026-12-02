#!/usr/bin/env python3
"""Render matched cold-vs-hot v13 comparisons on internal validation only."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from gaussian_render_helpers import prepare_cameras, rasterize
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_joint_gaussian_set_rectangular import (
    choose_records, gather_dense, resized_view_tensors, scale_intrinsics,
    select_dense_indices,
)
from train_unified_teacher_gaussian import (
    clone_dictionary, proportional_hw, visible_surface_ownership_gate,
)
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from unified_gaussian_decoder import (
    GAUSSIAN_KEYS, UnifiedGaussianAttributeDecoder,
    gather_compact_visible_patch_features,
)
from visualize_unified_v12_stratified import (
    FullSceneTeacherDataset, teacher_payload, tensor_image, montage, metric,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cold", type=Path, required=True)
    parser.add_argument("--hot", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def indexed_rows(payload):
    return {
        (row["scene"], int(row["k"])): row for row in payload["rows"]
    }


def choose_rows(cold_rows, hot_rows):
    selected = []
    used = set()
    for k in (1, 2, 4, 8):
        candidates = []
        for key, hot in hot_rows.items():
            if key[1] != k or key not in cold_rows:
                continue
            cold = cold_rows[key]
            delta = (
                float(hot["target_object_psnr_unified"])
                - float(cold["target_object_psnr_unified"])
            )
            candidates.append((delta, key[0], cold, hot))
        candidates.sort(key=lambda item: item[0])
        for label, quantile in (("hot_high", 0.90), ("median", 0.50), ("cold_high", 0.10)):
            centre = round(quantile * (len(candidates) - 1))
            order = sorted(range(len(candidates)), key=lambda index: abs(index - centre))
            chosen = next(
                candidates[index] for index in order
                if candidates[index][1] not in used
            )
            used.add(chosen[1])
            selected.append((f"k{k}_{label}", *chosen))
    return selected


def aggregate_arm(rows):
    keys = (
        "condition_psnr_unified", "condition_ssim_unified",
        "condition_object_psnr_unified", "condition_object_l1_unified",
        "target_psnr_unified", "target_ssim_unified",
        "target_object_psnr_unified", "target_object_l1_unified",
        "target_object_alpha_unified", "missing_object_active_fraction",
        "missing_object_active_opacity", "independent_selected_count",
        "density_selected_count",
    )
    result = {}
    for k in (1, 2, 4, 8):
        group = [row for (scene, row_k), row in rows.items() if row_k == k]
        result[f"k{k}"] = {
            key: float(np.mean([float(row[key]) for row in group]))
            for key in keys
        }
    return result


def load_decoder(checkpoint, config, device):
    decoder = UnifiedGaussianAttributeDecoder(
        visible_token_dim=2048,
        missing_feature_dim=int(config["query_dim"]),
        hidden_dim=int(config.get("unified_hidden_dim", 192)),
    ).to(device)
    decoder.load_state_dict(checkpoint["unified_decoder"])
    return decoder.eval()


def decode_arm(field, decoder, prediction, tokens, sample, config, selections):
    completion, _, _, frame, _ = decode_field(
        field, prediction, tokens, sample, config,
        posterior_tokens=None, sample_latent=False, force_prior=True,
    )
    visible = clone_dictionary(gather_dense(prediction, selections))
    missing = clone_dictionary(completion)
    source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    visible_features, visible_index = gather_compact_visible_patch_features(
        tokens, selections, source_hw, patch_size=int(config.get("patch_size", 14))
    )
    gate, ownership = visible_surface_ownership_gate(
        prediction, sample, selections, config
    )
    unified, unified_missing, _ = decoder(
        visible, visible_features, missing, missing["_decoder_features"],
        frame.centre, frame.radius,
        visible_feature_index=visible_index, visible_residual_gate=gate,
    )
    return visible, unified, unified_missing, frame, ownership


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cold_config = json.loads((args.cold / "config.json").read_text())
    hot_config = json.loads((args.hot / "config.json").read_text())
    for key in (
        "train_scenes", "validation_scenes", "steps", "condition_counts",
        "validation_condition_counts", "target_views_by_k",
    ):
        if cold_config[key] != hot_config[key]:
            raise RuntimeError(f"matched protocol differs at {key}")
    cold_validation = json.loads((args.cold / "paired_validation.json").read_text())
    hot_validation = json.loads((args.hot / "paired_validation.json").read_text())
    if cold_validation.get("test_split_accessed") is not False:
        raise RuntimeError("cold arm accessed sealed test split")
    if hot_validation.get("test_split_accessed") is not False:
        raise RuntimeError("hot arm accessed sealed test split")
    cold_rows = indexed_rows(cold_validation)
    hot_rows = indexed_rows(hot_validation)
    selected = choose_rows(cold_rows, hot_rows)
    cold_aggregate = aggregate_arm(cold_rows)
    hot_aggregate = aggregate_arm(hot_rows)
    comparison = {}
    for k in (1, 2, 4, 8):
        name = f"k{k}"
        comparison[name] = {
            "cold": cold_aggregate[name],
            "hot": hot_aggregate[name],
            "hot_minus_cold": {
                key: hot_aggregate[name][key] - cold_aggregate[name][key]
                for key in cold_aggregate[name]
            },
        }
    (args.output / "parameter_comparison.json").write_text(json.dumps({
        "protocol": "v13_matched300_cold_hot_internal_validation",
        "cold_summary": json.loads((args.cold / "summary.json").read_text()),
        "hot_summary": json.loads((args.hot / "summary.json").read_text()),
        "aggregate": comparison,
        "test_split_accessed": False,
    }, indent=2) + "\n")

    protocol = load_uco3d_protocol(args.protocol_dir)
    validation_records = choose_records(
        protocol["validation_scenes"], int(cold_config["validation_scenes"])
    )
    record_by_scene = {record["sequence_name"]: record for record in validation_records}
    index_by_scene = {
        record["sequence_name"]: index for index, record in enumerate(validation_records)
    }
    requested = {scene for _, _, scene, _, _ in selected}
    records = [record_by_scene[scene] for scene in requested]

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    cold_checkpoint = torch.load(args.cold / "last.pt", map_location="cpu")
    hot_checkpoint = torch.load(args.hot / "last.pt", map_location="cpu")
    model_args = argparse.Namespace(
        stage2a=args.stage2a, initial_field=args.cold / "last.pt",
        resume_checkpoint=None, initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, cold_field, _ = load_model_and_field(model_args, cold_config, device)
    model.eval(); cold_field.requires_grad_(False).eval()
    cold_field.load_state_dict(cold_checkpoint["field"])
    hot_field = copy.deepcopy(cold_field)
    hot_field.load_state_dict(hot_checkpoint["field"])
    hot_field.requires_grad_(False).eval()
    cold_decoder = load_decoder(cold_checkpoint, cold_config, device)
    hot_decoder = load_decoder(hot_checkpoint, hot_config, device)

    adapter = UCO3DRealKAdapter(
        args.uco3d_root, records, image_size=int(cold_config["long_side"]),
        load_teacher_gaussians=True, preprocess_mode="vggt_long_side_crop",
        long_side=int(cold_config["long_side"]),
        patch_size=int(cold_config.get("patch_size", 14)),
        minimum_short_side=int(cold_config.get("minimum_short_side", 168)),
    )
    teacher_dataset = FullSceneTeacherDataset(args.uco3d_root, records)
    manifest = []
    for item_index, (stratum, row_delta, scene, cold_row, hot_row) in enumerate(selected, 1):
        k = int(cold_row["k"])
        record = record_by_scene[scene]
        step = 300000 + index_by_scene[scene]
        target_count = int(
            cold_config.get("target_views_by_k", {}).get(
                str(k), cold_config["target_views"]
            )
        )
        policy = "distributed" if (step // max(k, 1)) % 2 == 0 else "clustered"
        sample = adapter.load_sample(
            record, step=step, condition_count=k,
            target_count=target_count, policy=policy,
        )
        source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
        render_hw = proportional_hw(source_hw, int(cold_config["render_long_side"]))
        with torch.inference_mode():
            prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
            selections = select_dense_indices(
                prediction, sample["valid"], int(cold_config["base_budget_per_view"])
            )
            visible, cold_final, cold_missing, frame, ownership = decode_arm(
                cold_field, cold_decoder, prediction, tokens, sample,
                cold_config, selections,
            )
            _, hot_final, hot_missing, _, _ = decode_arm(
                hot_field, hot_decoder, prediction, tokens, sample,
                hot_config, selections,
            )
            condition_extrinsics, condition_intrinsics, bottom = prepare_cameras(
                prediction, render_hw, source_hw=source_hw
            )
            target_extrinsics, target_intrinsics, _ = align_dataset_cameras(
                prediction, sample, frame, device,
                mode=str(cold_config.get("camera_alignment_mode", "hybrid_condition_sim3")),
            )
            target_intrinsics = scale_intrinsics(target_intrinsics, source_hw, render_hw)
            targets, masks, valids = resized_view_tensors(
                sample["target_gt"], sample["target_mask"],
                sample["target_valid"], render_hw, device,
            )
            target_candidates = []
            for slot in range(target_count):
                cold_rgb, cold_alpha = rasterize(
                    cold_final, target_extrinsics[slot], target_intrinsics[slot],
                    bottom, render_hw,
                )
                hot_rgb, hot_alpha = rasterize(
                    hot_final, target_extrinsics[slot], target_intrinsics[slot],
                    bottom, render_hw,
                )
                cold_metric = metric(
                    cold_rgb, cold_alpha, targets[slot], masks[slot], valids[slot]
                )
                hot_metric = metric(
                    hot_rgb, hot_alpha, targets[slot], masks[slot], valids[slot]
                )
                delta = hot_metric["object_psnr"] - cold_metric["object_psnr"]
                target_candidates.append((
                    abs(delta - row_delta), slot, cold_rgb, cold_alpha,
                    hot_rgb, hot_alpha, cold_metric, hot_metric,
                ))
            target_candidates.sort(key=lambda item: item[0])
            (
                _, slot, cold_rgb, cold_alpha, hot_rgb, hot_alpha,
                cold_metric, hot_metric,
            ) = target_candidates[0]
            visible_rgb, visible_alpha = rasterize(
                visible, target_extrinsics[slot], target_intrinsics[slot],
                bottom, render_hw,
            )
            cold_missing_rgb, cold_missing_alpha = rasterize(
                cold_missing, target_extrinsics[slot], target_intrinsics[slot],
                bottom, render_hw,
            )
            hot_missing_rgb, hot_missing_alpha = rasterize(
                hot_missing, target_extrinsics[slot], target_intrinsics[slot],
                bottom, render_hw,
            )
            condition_targets, _, _ = resized_view_tensors(
                sample["condition_gt"], sample["condition_mask"],
                sample["valid"], render_hw, device,
            )
            teacher_splats = teacher_dataset.load(
                scene, sample["target_views"][slot]["frame_number"]
            )
            teacher = teacher_payload(teacher_splats, device)
            teacher_view = sample["target_views"][slot]
            teacher_extrinsic = torch.as_tensor(
                teacher_view["extrinsic"], device=device, dtype=torch.float32
            )
            teacher_intrinsic = torch.as_tensor(
                teacher_view["intrinsic"], device=device, dtype=torch.float32
            )[None]
            teacher_intrinsic = scale_intrinsics(
                teacher_intrinsic, source_hw, render_hw
            )[0]
            teacher_rgb, teacher_alpha = rasterize(
                teacher, teacher_extrinsic, teacher_intrinsic, bottom, render_hw
            )
            cold_missing_metric = metric(
                cold_missing_rgb, cold_missing_alpha, targets[slot], masks[slot], valids[slot]
            )
            hot_missing_metric = metric(
                hot_missing_rgb, hot_missing_alpha, targets[slot], masks[slot], valids[slot]
            )

        panels = [
            (f"1. Input GT (K={k})", montage(
                [tensor_image(value) for value in condition_targets], render_hw
            )),
            ("2. Target GT", tensor_image(targets[slot])),
            ("3. Frozen VGGT visible reconstruction", tensor_image(visible_rgb)),
            ("4. Full-scene Teacher", tensor_image(teacher_rgb)),
            (f"5. Cold completion only\nobject alpha {cold_missing_metric['object_alpha']:.3f}", tensor_image(cold_missing_rgb)),
            (f"6. Cold final\nobject PSNR {cold_metric['object_psnr']:.2f}", tensor_image(cold_rgb)),
            (f"7. Hot completion only\nobject alpha {hot_missing_metric['object_alpha']:.3f}", tensor_image(hot_missing_rgb)),
            (f"8. Hot final\nobject PSNR {hot_metric['object_psnr']:.2f}", tensor_image(hot_rgb)),
        ]
        figure, axes = plt.subplots(2, 4, figsize=(18, 9.5))
        for axis, (title, image) in zip(axes.flat, panels):
            axis.imshow(image); axis.set_title(title, fontsize=10); axis.axis("off")
        figure.suptitle(
            f"{stratum} | {scene} | K={k} | {policy} | target {slot + 1}/{target_count}\n"
            f"matched validation mean hot-cold object PSNR {row_delta:+.3f} dB; "
            "direct Gaussian renders, no GT-background compositing",
            fontsize=12,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.93))
        filename = (
            f"{stratum}_{scene}_K{k}_cold{cold_metric['object_psnr']:.2f}_"
            f"hot{hot_metric['object_psnr']:.2f}.png"
        )
        figure.savefig(args.output / filename, dpi=170)
        plt.close(figure)
        manifest.append({
            "stratum": stratum, "scene": scene, "k": k, "file": filename,
            "policy": policy, "target_slot": slot,
            "row_hot_minus_cold_object_psnr": row_delta,
            "cold_row": cold_row, "hot_row": hot_row,
            "cold_target": cold_metric, "hot_target": hot_metric,
            "cold_completion": cold_missing_metric,
            "hot_completion": hot_missing_metric,
            "surface_ownership": ownership,
        })
        print(
            f"[compare {item_index}/{len(selected)}] {scene} K={k} "
            f"cold={cold_metric['object_psnr']:.3f} "
            f"hot={hot_metric['object_psnr']:.3f} file={filename}", flush=True,
        )
        torch.cuda.empty_cache()

    (args.output / "manifest.json").write_text(json.dumps({
        "protocol": "v13_matched300_cold_hot_internal_validation",
        "selection": "Per-K 90/50/10 percentiles of hot-minus-cold final object PSNR",
        "test_split_accessed": False,
        "direct_render_no_gt_background_composite": True,
        "rows": manifest,
    }, indent=2) + "\n")
    print(f"[complete] wrote {len(manifest)} comparisons to {args.output}", flush=True)


if __name__ == "__main__":
    main()
