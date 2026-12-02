#!/usr/bin/env python3
"""Export stratified, direct-render eight-panel comparisons for unified v12.

Only the frozen 300-scene internal validation split is read.  No panel copies
the target GT background into a model render.  Rows are selected at the 90th,
50th and 10th percentiles of object-PSNR gain independently for every K.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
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
    completion_condition_visibility_gate,
    concatenate,
    proportional_hw,
    visible_budget,
    visible_surface_ownership_gate,
)
from train_visibility_complement_field import decode_field, load_model_and_field
from uco3d import UCO3DDataset
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from unified_gaussian_decoder import (
    GAUSSIAN_KEYS,
    UnifiedGaussianAttributeDecoder,
    gather_compact_visible_patch_features,
)
from train_teacher_sparse_voxel_autoencoder import SH0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


class FullSceneTeacherDataset:
    def __init__(self, root: Path, records: list[dict]):
        builder = UCO3DFrameDataBuilder(
            dataset_root=str(root), load_images=False, load_masks=False,
            load_gaussian_splats=True,
            gaussian_splats_truncate_background=False,
            gaussian_splats_load_higher_order_harms=False,
            load_depths=False, load_depth_masks=False,
            load_sparse_point_clouds=False, load_point_clouds=False,
            load_segmented_point_clouds=False, box_crop=False,
            apply_alignment=True, gaussian_splat_cache_size=1,
        )
        self.dataset = UCO3DDataset(
            frame_data_builder=builder,
            sqlite_metadata_file=str(root / "metadata.sqlite"),
            pick_sequences=tuple(record["sequence_name"] for record in records),
        )

    def load(self, scene: str, frame_number: int):
        return self.dataset[scene, int(frame_number)].sequence_gaussian_splats


def teacher_payload(splats, device):
    active = torch.isfinite(splats.means).all(dim=1)
    active &= torch.sigmoid(splats.opacities.flatten()) > 0.01
    return {
        "xyz": splats.means[active].float().to(device),
        "scale": torch.exp(splats.scales[active].float()).clamp(1e-6, 2.0).to(device),
        "opacity": torch.sigmoid(splats.opacities[active].float()).reshape(-1, 1).to(device),
        "color": (0.5 + SH0 * splats.sh0[active].float()).clamp(0, 1).to(device),
        "rotation": torch.nn.functional.normalize(
            splats.quats[active].float(), dim=-1, eps=1e-8
        ).to(device),
    }


def tensor_image(value: torch.Tensor) -> Image.Image:
    value = value.detach().float().clamp(0, 1)
    if value.ndim == 2:
        value = value[None].expand(3, -1, -1)
    elif value.ndim == 3 and value.shape[0] == 1:
        value = value.expand(3, -1, -1)
    array = (value.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def montage(images: list[Image.Image], output_hw: tuple[int, int]) -> Image.Image:
    height, width = output_hw
    count = max(1, len(images))
    columns = min(4, count)
    rows = (count + columns - 1) // columns
    cell_width = max(1, width // columns)
    cell_height = max(1, height // rows)
    canvas = Image.new("RGB", (width, height), "black")
    for index, image in enumerate(images):
        thumb = image.copy()
        thumb.thumbnail((cell_width, cell_height), Image.Resampling.LANCZOS)
        x = (index % columns) * cell_width + (cell_width - thumb.width) // 2
        y = (index // columns) * cell_height + (cell_height - thumb.height) // 2
        canvas.paste(thumb, (x, y))
    return canvas


def metric(rgb, alpha, target, mask, valid):
    values = view_metrics(rgb, alpha, target, mask, valid)
    return {
        key: float(value) for key, value in values.items()
        if key not in ("loss", "object_loss", "object_dssim_loss")
    }


def choose_rows(rows):
    selected = []
    used_scenes = set()
    quantiles = (("high", 0.90), ("median", 0.50), ("low", 0.10))
    for k in (1, 2, 4, 8):
        group = [row for row in rows if int(row["k"]) == k]
        group.sort(
            key=lambda row: float(row["target_object_psnr_unified"])
            - float(row["target_object_psnr_anchor"])
        )
        for label, quantile in quantiles:
            centre = round(quantile * (len(group) - 1))
            offsets = [0]
            for offset in range(1, len(group)):
                offsets.extend((-offset, offset))
            chosen = None
            for offset in offsets:
                index = centre + offset
                if 0 <= index < len(group) and group[index]["scene"] not in used_scenes:
                    chosen = group[index]
                    break
            if chosen is None:
                chosen = group[centre]
            used_scenes.add(chosen["scene"])
            selected.append((f"k{k}_{label}", chosen))
    return selected


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.experiment / "config.json").read_text())
    validation = json.loads((args.experiment / "paired_validation.json").read_text())
    if validation.get("test_split_accessed") is not False:
        raise RuntimeError("sealed test split guard is not active")
    selected = choose_rows(validation["rows"])

    protocol = load_uco3d_protocol(args.protocol_dir)
    records_all = choose_records(
        protocol["validation_scenes"], int(config["validation_scenes"])
    )
    index_by_scene = {
        record["sequence_name"]: index for index, record in enumerate(records_all)
    }
    requested = {row["scene"] for _, row in selected}
    record_by_scene = {
        record["sequence_name"]: record
        for record in records_all if record["sequence_name"] in requested
    }

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a, initial_field=args.initial_field,
        resume_checkpoint=None, initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, _ = load_model_and_field(model_args, config, device)
    # Keep the same OOM-safe, numerically equivalent dense-head streaming used
    # by the v14.1 training run.  The aggregator/camera still see all K views.
    model._dense_head_frames_chunk_size = int(
        config.get("dense_head_frames_chunk_size", 0) or 0
    )
    model._release_depth = False
    checkpoint = torch.load(args.experiment / "last.pt", map_location="cpu")
    decoder = UnifiedGaussianAttributeDecoder(
        visible_token_dim=2048,
        missing_feature_dim=int(config["query_dim"]),
        hidden_dim=int(config.get("unified_hidden_dim", 192)),
        latent_count=int(config.get("unified_latent_count", 0)),
        latent_depth=int(config.get("unified_latent_depth", 2)),
        latent_heads=int(config.get("unified_latent_heads", 8)),
        latent_memory_limit=int(config.get("unified_latent_memory_limit", 4096)),
        object_final_scale_cap_ratio=float(
            config.get("object_final_scale_cap_ratio", 0.0)
        ),
        background_final_scale_cap_ratio=float(
            config.get("background_final_scale_cap_ratio", 0.0)
        ),
    ).to(device)
    decoder.load_state_dict(checkpoint["unified_decoder"])
    if checkpoint.get("field") is not None:
        field.load_state_dict(checkpoint["field"])
    named_parameters = dict(model.named_parameters())
    for name, value in checkpoint.get("vggt_trainable", {}).items():
        if name in named_parameters:
            named_parameters[name].data.copy_(value)
    model.requires_grad_(False).eval()
    field.requires_grad_(False).eval()
    decoder.eval()
    records = list(record_by_scene.values())
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, records, image_size=int(config["long_side"]),
        load_teacher_gaussians=True, preprocess_mode="vggt_long_side_crop",
        long_side=int(config["long_side"]),
        patch_size=int(config.get("patch_size", 14)),
        minimum_short_side=int(config.get("minimum_short_side", 168)),
    )
    full_teacher = FullSceneTeacherDataset(args.uco3d_root, records)

    manifest = []
    for item_index, (stratum, validation_row) in enumerate(selected, 1):
        scene = validation_row["scene"]
        k = int(validation_row["k"])
        record = record_by_scene[scene]
        scene_index = index_by_scene[scene]
        step = 300000 + scene_index
        target_count = int(
            config.get("target_views_by_k", {}).get(str(k), config["target_views"])
        )
        policy = "distributed" if (step // max(k, 1)) % 2 == 0 else "clustered"
        sample = adapter.load_sample(
            record, step=step, condition_count=k,
            target_count=target_count, policy=policy,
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
                prediction, sample["valid"], visible_budget(config, k)
            )
            visible_anchor = clone_dictionary(gather_dense(prediction, selections))
            missing_anchor = clone_dictionary(completion)
            visible_features, visible_feature_index = gather_compact_visible_patch_features(
                tokens, selections, source_hw,
                patch_size=int(config.get("patch_size", 14)),
            )
            visible_gate, ownership = visible_surface_ownership_gate(
                prediction, sample, selections, config
            )
            unified, unified_missing, _ = decoder(
                visible_anchor, visible_features,
                missing_anchor, missing_anchor["_decoder_features"],
                frame.centre, frame.radius,
                visible_feature_index=visible_feature_index,
                visible_residual_gate=visible_gate,
            )
            visible_count = int(visible_anchor["xyz"].shape[0])
            completion_gate_metrics = {}
            if bool(config.get("completion_condition_visibility_gate", False)):
                unified_missing, _, _, completion_gate_metrics = (
                    completion_condition_visibility_gate(
                        unified_missing, prediction, sample, frame, config, k
                    )
                )
                unified = dict(unified)
                unified["opacity"] = torch.cat(
                    (unified["opacity"][:visible_count], unified_missing["opacity"]),
                    dim=0,
                )
            unified_visible = {
                key: unified[key][:visible_count] for key in GAUSSIAN_KEYS
            }
            # The historical validation field called visible+raw-proposal
            # Gaussians "anchor".  For user-facing panels, reconstruction
            # must mean the actual VGGT-visible set before any completion.
            reconstruction = visible_anchor

            condition_extrinsics, condition_intrinsics, bottom = prepare_cameras(
                prediction, render_hw, source_hw=source_hw
            )
            target_extrinsics, target_intrinsics, _ = align_dataset_cameras(
                prediction, sample, frame, device,
                mode=str(config.get("camera_alignment_mode", "hybrid_condition_sim3")),
            )
            target_intrinsics = scale_intrinsics(
                target_intrinsics, source_hw, render_hw
            )
            targets, masks, valids = resized_view_tensors(
                sample["target_gt"], sample["target_mask"],
                sample["target_valid"], render_hw, device,
            )

            # Choose the target whose per-view object gain is closest to the
            # scene-row mean, avoiding a cherry-picked best target view.
            row_delta = (
                float(validation_row["target_object_psnr_unified"])
                - float(validation_row["target_object_psnr_anchor"])
            )
            target_candidates = []
            for slot in range(target_count):
                anchor_rgb, anchor_alpha = rasterize(
                    reconstruction, target_extrinsics[slot], target_intrinsics[slot],
                    bottom, render_hw,
                )
                unified_rgb, unified_alpha = rasterize(
                    unified, target_extrinsics[slot], target_intrinsics[slot],
                    bottom, render_hw,
                )
                anchor_metric = metric(
                    anchor_rgb, anchor_alpha, targets[slot], masks[slot], valids[slot]
                )
                unified_metric = metric(
                    unified_rgb, unified_alpha, targets[slot], masks[slot], valids[slot]
                )
                delta = unified_metric["object_psnr"] - anchor_metric["object_psnr"]
                target_candidates.append((
                    abs(delta - row_delta), slot, anchor_rgb, anchor_alpha,
                    unified_rgb, unified_alpha, anchor_metric, unified_metric,
                ))
            target_candidates.sort(key=lambda item: item[0])
            (
                _, target_slot, anchor_rgb, anchor_alpha,
                unified_rgb, unified_alpha, anchor_metric, unified_metric,
            ) = target_candidates[0]
            visible_rgb, visible_alpha = rasterize(
                unified_visible, target_extrinsics[target_slot],
                target_intrinsics[target_slot], bottom, render_hw,
            )
            missing_rgb, missing_alpha = rasterize(
                unified_missing, target_extrinsics[target_slot],
                target_intrinsics[target_slot], bottom, render_hw,
            )
            input_gt_images = []
            input_render_images = []
            input_metrics = []
            condition_targets, condition_masks, condition_valids = resized_view_tensors(
                sample["condition_gt"], sample["condition_mask"],
                sample["valid"], render_hw, device,
            )
            for slot in range(k):
                input_rgb, input_alpha = rasterize(
                    unified, condition_extrinsics[slot], condition_intrinsics[slot],
                    bottom, render_hw,
                )
                input_gt_images.append(tensor_image(condition_targets[slot]))
                input_render_images.append(tensor_image(input_rgb))
                input_metrics.append(metric(
                    input_rgb, input_alpha, condition_targets[slot],
                    condition_masks[slot], condition_valids[slot],
                ))

            teacher_splats = full_teacher.load(
                scene, sample["target_views"][target_slot]["frame_number"]
            )
            teacher = teacher_payload(teacher_splats, device)
            teacher_view = sample["target_views"][target_slot]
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
            teacher_metric = metric(
                teacher_rgb, teacher_alpha, targets[target_slot],
                masks[target_slot], valids[target_slot],
            )

        target = targets[target_slot]
        target_mask = (masks[target_slot] * valids[target_slot]).clamp(0, 1)
        masked_error = (
            (unified_rgb - target).abs().mean(dim=0, keepdim=True)
            * target_mask
        ).clamp(0, 1)
        input_psnr = float(np.mean([value["psnr"] for value in input_metrics]))
        target_delta = unified_metric["object_psnr"] - anchor_metric["object_psnr"]
        panels = [
            (f"1. Input GT (K={k})", montage(input_gt_images, render_hw)),
            ("2. Target GT", tensor_image(target)),
            (f"3. Input unified render\nmean PSNR {input_psnr:.2f}", montage(input_render_images, render_hw)),
            (f"4. Target reconstruction only\nobject PSNR {anchor_metric['object_psnr']:.2f}", tensor_image(anchor_rgb)),
            (f"5. Target completion only\nobject alpha {metric(missing_rgb, missing_alpha, target, masks[target_slot], valids[target_slot])['object_alpha']:.3f}", tensor_image(missing_rgb)),
            (f"6. Target full-scene Teacher\nobject PSNR {teacher_metric['object_psnr']:.2f}", tensor_image(teacher_rgb)),
            (f"7. Reconstruction + completion\nobject PSNR {unified_metric['object_psnr']:.2f} ({target_delta:+.2f})", tensor_image(unified_rgb)),
            ("8. Object-masked absolute error", tensor_image(masked_error)),
        ]
        figure, axes = plt.subplots(2, 4, figsize=(18, 9.5))
        for axis, (title, image) in zip(axes.flat, panels):
            axis.imshow(image)
            axis.set_title(title, fontsize=10)
            axis.axis("off")
        figure.suptitle(
            f"{stratum} | {scene} | K={k} | policy={policy} | "
            f"representative target {target_slot + 1}/{target_count}\n"
            f"validation-row object PSNR: "
            f"{validation_row['target_object_psnr_anchor']:.2f} -> "
            f"{validation_row['target_object_psnr_unified']:.2f} "
            f"({row_delta:+.2f} dB); direct renders, no GT-background compositing",
            fontsize=12,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.93))
        filename = (
            f"{stratum}_{scene}_K{k}_objpsnr"
            f"{anchor_metric['object_psnr']:.2f}_to_"
            f"{unified_metric['object_psnr']:.2f}.png"
        )
        figure.savefig(args.output / filename, dpi=170)
        plt.close(figure)
        manifest.append({
            "stratum": stratum, "scene": scene, "k": k,
            "policy": policy, "target_slot": target_slot,
            "target_count": target_count, "file": filename,
            "validation_row": validation_row,
            "representative_target": {
                "anchor": anchor_metric, "unified": unified_metric,
                "teacher": teacher_metric, "input_mean_psnr": input_psnr,
            },
            "gaussians": {
                "visible": visible_count,
                "completion": int(unified_missing["xyz"].shape[0]),
                "teacher_full_scene": int(teacher["xyz"].shape[0]),
            },
            "surface_ownership": ownership,
            "completion_visibility": completion_gate_metrics,
        })
        print(
            f"[visual {item_index}/{len(selected)}] {stratum} scene={scene} "
            f"K={k} object={anchor_metric['object_psnr']:.3f}->"
            f"{unified_metric['object_psnr']:.3f} file={filename}",
            flush=True,
        )
        del prediction, tokens, completion, unified, unified_missing
        torch.cuda.empty_cache()

    (args.output / "manifest.json").write_text(json.dumps({
        "protocol": "uco3d_internal_validation_only_v12_stratified",
        "selection": "Per-K 90th/50th/10th percentile of scene-row target object PSNR gain",
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "direct_render_no_gt_background_composite": True,
        "checkpoint_step": int(checkpoint["step"]),
        "rows": manifest,
    }, indent=2) + "\n")
    print(f"[complete] wrote {len(manifest)} panels to {args.output}", flush=True)


if __name__ == "__main__":
    main()
