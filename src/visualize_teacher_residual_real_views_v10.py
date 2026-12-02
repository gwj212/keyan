#!/usr/bin/env python3
"""Create user-facing real-camera eight-panel comparisons for v10."""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from gsplat import rasterization
from train_teacher_hierarchical_surface_autoencoder import (
    build_model,
    canonical_cameras,
    image_dssim,
    prepare_residual_teacher,
    projected_center_visibility,
)
from train_teacher_latent_autoencoder import TeacherDataset
from train_teacher_sparse_voxel_autoencoder import SH0
from uco3d import UCO3DDataset
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--use-full-scene-background", action="store_true")
    return parser.parse_args()


def subset_splats(splats, keep: torch.Tensor):
    payload = dataclasses.asdict(splats)
    for key, value in payload.items():
        if torch.is_tensor(value):
            payload[key] = value[keep]
    return type(splats)(**payload)


class FullSceneTeacherDataset:
    """Load the untruncated per-sequence Teacher 3DGS and foreground mask."""

    def __init__(self, root: Path, records: list[dict]):
        builder = UCO3DFrameDataBuilder(
            dataset_root=str(root),
            load_images=False,
            load_depths=False,
            load_depth_masks=False,
            load_masks=False,
            load_gaussian_splats=True,
            gaussian_splats_truncate_background=False,
            gaussian_splats_load_higher_order_harms=False,
            load_sparse_point_clouds=False,
            load_point_clouds=False,
            load_segmented_point_clouds=False,
            box_crop=False,
            apply_alignment=True,
            gaussian_splat_cache_size=2,
        )
        self.dataset = UCO3DDataset(
            frame_data_builder=builder,
            sqlite_metadata_file=str(root / "metadata.sqlite"),
            pick_sequences=tuple(record["sequence_name"] for record in records),
        )

    def load(self, scene: str, frame_number: int):
        return self.dataset[scene, int(frame_number)].sequence_gaussian_splats


def payload_from_splats(splats, selector, device):
    selector = selector.to(splats.means.device)
    return {
        "xyz": splats.means[selector].float().to(device),
        "scale": torch.exp(splats.scales[selector].float()).clamp(1e-6, 2.0).to(device),
        "opacity": torch.sigmoid(splats.opacities[selector].flatten().float()).to(device),
        "rgb": (0.5 + SH0 * splats.sh0[selector].float()).clamp(0, 1).to(device),
        "quaternion": torch.nn.functional.normalize(
            splats.quats[selector].float(), dim=-1, eps=1e-8
        ).to(device),
    }


def predicted_world_payload(prediction, center, radius):
    valid = prediction["dense_valid_mask"][0]
    return {
        "xyz": prediction["dense_xyz"][0, valid].float() * radius + center,
        "scale": torch.exp(prediction["dense_log_scale"][0, valid].float()).clamp(1e-6, 2.0) * radius,
        "opacity": prediction["dense_opacity"][0, valid, 0].float().clamp(1e-5, 1 - 1e-5),
        "rgb": prediction["dense_rgb"][0, valid].float().clamp(0, 1),
        "quaternion": prediction["dense_quaternion"][0, valid].float(),
    }


def merge_payload(*payloads):
    return {key: torch.cat([item[key] for item in payloads], dim=0) for key in payloads[0]}


def render(payload, viewmat, intrinsic, height, width):
    rgb, alpha, _ = rasterization(
        means=payload["xyz"], quats=payload["quaternion"], scales=payload["scale"],
        opacities=payload["opacity"], colors=payload["rgb"],
        viewmats=viewmat[None].float(), Ks=intrinsic[None].float(),
        width=width, height=height, sh_degree=None, near_plane=0.01, far_plane=100.0,
    )
    rgb = rgb[0, ..., :3].clamp(0, 1)
    alpha = alpha[0].clamp(0, 1)
    return (rgb + 1.0 - alpha).clamp(0, 1)


def render_view(payload, view, device):
    height, width = int(view["height"]), int(view["width"])
    viewmat = torch.eye(4, device=device)
    viewmat[:3] = torch.as_tensor(view["extrinsic"], device=device)
    intrinsic = torch.as_tensor(view["intrinsic"], device=device)
    return render(payload, viewmat, intrinsic, height, width)


def canonical_overview(normalized_features, quaternion, device, size=320):
    payload = {
        "xyz": normalized_features[:, :3].float(),
        "scale": torch.exp(normalized_features[:, 3:6].float()).clamp(1e-6, 2.0),
        "opacity": normalized_features[:, 6].float().clamp(1e-5, 1 - 1e-5),
        "rgb": normalized_features[:, 7:10].float().clamp(0, 1),
        "quaternion": quaternion.float(),
    }
    viewmats, intrinsics = canonical_cameras(device, torch.float32, size)
    return render(payload, viewmats[0], intrinsics[0], size, size)


def metrics(prediction, target, mask=None):
    if mask is None:
        weight = torch.ones_like(target[..., :1])
    else:
        weight = mask[..., None].float()
    denominator = (weight.sum() * 3.0).clamp_min(1.0)
    mse = (((prediction - target) ** 2) * weight).sum() / denominator
    l1 = ((prediction - target).abs() * weight).sum() / denominator
    prediction_chw = prediction.permute(2, 0, 1)[None]
    target_chw = target.permute(2, 0, 1)[None]
    mu_x = torch.nn.functional.avg_pool2d(prediction_chw, 3, 1, 1)
    mu_y = torch.nn.functional.avg_pool2d(target_chw, 3, 1, 1)
    sigma_x = torch.nn.functional.avg_pool2d(prediction_chw.square(), 3, 1, 1) - mu_x.square()
    sigma_y = torch.nn.functional.avg_pool2d(target_chw.square(), 3, 1, 1) - mu_y.square()
    sigma_xy = torch.nn.functional.avg_pool2d(prediction_chw * target_chw, 3, 1, 1) - mu_x * mu_y
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim_map = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x.square() + mu_y.square() + c1) * (sigma_x + sigma_y + c2)
    ).clamp_min(1e-8)
    if mask is None:
        ssim = ssim_map.mean()
    else:
        ssim_weight = mask[None, None].float()
        ssim = (ssim_map * ssim_weight).sum() / (ssim_weight.sum() * 3.0).clamp_min(1.0)
    return {"psnr": float(-10.0 * torch.log10(mse.clamp_min(1e-12))), "ssim": float(ssim), "l1": float(l1)}


def composite_real_background(foreground_render, ground_truth, object_mask):
    """Display the foreground render over the real image background.

    The background is copied from GT for visual context only. Metrics are
    always computed on the uncomposited render inside object_mask.
    """
    weight = object_mask[..., None].float()
    return foreground_render * weight + ground_truth * (1.0 - weight)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    validation = json.loads(args.validation.read_text())
    rows = validation["rows"]
    ranked = sorted(rows, key=lambda row: row["dense_chamfer"])
    middle = len(ranked) // 2
    count_ranked = sorted(
        rows,
        key=lambda row: abs(math.log(max(float(row["dense_count_ratio"]), 1e-8))),
        reverse=True,
    )
    selected = []
    for group, candidates in (
        ("best", ranked[:3]),
        ("median", ranked[middle - 1:middle + 2]),
        ("worst", ranked[-3:]),
        ("count_failure", count_ranked[:3]),
    ):
        for group_index, row in enumerate(candidates, 1):
            selected.append((f"{group}_{group_index:02d}", row))
    names = {row["scene"] for _, row in selected}

    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    all_records = protocol["validation_scenes"]
    indices = {record["sequence_name"]: i for i, record in enumerate(all_records)}
    records = {record["sequence_name"]: record for record in all_records if record["sequence_name"] in names}
    teacher_dataset = TeacherDataset(args.uco3d_root, list(records.values()))
    full_scene_dataset = (
        FullSceneTeacherDataset(args.uco3d_root, list(records.values()))
        if args.use_full_scene_background else None
    )
    image_adapter = UCO3DRealKAdapter(
        args.uco3d_root, list(records.values()), image_size=518,
        load_teacher_gaussians=False, preprocess_mode="vggt_long_side_crop",
        long_side=518, patch_size=14, minimum_short_side=168,
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = build_model(config, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    condition_counts = [int(value) for value in config["condition_counts"]]
    manifest = []
    for rank_name, row in selected:
        scene = row["scene"]
        record = records[scene]
        frames = [int(value) for value in record["geometry_audit"]["selected_frame_numbers"]]
        k = condition_counts[indices[scene] % len(condition_counts)]
        condition_positions = torch.linspace(0, len(frames) - 1, min(k, len(frames))).round().long().tolist()
        condition_set = set(int(value) for value in condition_positions)
        candidates = [i for i in range(len(frames)) if i not in condition_set]
        target_position = max(candidates, key=lambda i: min(abs(i - c) for c in condition_set))
        input_frame = frames[int(condition_positions[0])]
        target_frame = frames[target_position]
        input_view, input_gt, input_mask, _, _ = image_adapter._loaded(scene, input_frame)
        target_view, target_gt, target_mask, _, _ = image_adapter._loaded(scene, target_frame)
        input_gt = input_gt.permute(1, 2, 0).to(device)
        target_gt = target_gt.permute(1, 2, 0).to(device)
        input_mask = input_mask.to(device) >= 0.5
        target_mask = target_mask.to(device) >= 0.5

        truncated_splats, condition_cameras = teacher_dataset.load_with_condition_cameras(record, k)
        background = None
        background_count = 0
        if full_scene_dataset is not None:
            full_splats = full_scene_dataset.load(scene, input_frame)
            if full_splats is None or full_splats.fg_mask is None:
                raise RuntimeError(f"{scene}: full-scene splats or fg_mask unavailable")
            foreground_keep = full_splats.fg_mask.reshape(-1) >= 0.5
            background_keep = ~foreground_keep
            full_active = torch.isfinite(full_splats.means).all(dim=1)
            full_active &= torch.sigmoid(full_splats.opacities.flatten()) > 0.02
            foreground_keep &= full_active
            background_keep &= full_active
            splats = subset_splats(full_splats, foreground_keep)
            background = payload_from_splats(full_splats, background_keep, device)
            background_count = int(background_keep.sum())
        else:
            splats = truncated_splats
        visibility = projected_center_visibility(
            splats, condition_cameras, int(config["visibility_render_size"]), device,
            cell_size=int(config["visibility_cell_size"]),
        )
        active = torch.isfinite(splats.means).all(dim=1)
        active &= torch.sigmoid(splats.opacities.flatten()) > 0.02
        visible = visibility.any(dim=0).cpu()
        base = payload_from_splats(splats, active & visible, device)
        missing = payload_from_splats(splats, active & ~visible, device)
        complete = payload_from_splats(splats, active, device)
        teacher = prepare_residual_teacher(
            splats, visible, int(config["teacher_points"]), device
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(teacher["base"]["features"][None])
        predicted = predicted_world_payload(
            prediction, teacher["center"].to(device), teacher["radius"].to(device)
        )
        merged = merge_payload(base, predicted)

        overview = canonical_overview(
            teacher["base"]["features"], teacher["base"]["quaternion"], device
        )
        if background is None:
            input_payload = base
            target_base_payload = base
            target_teacher_payload = complete
            target_completion_payload = predicted
            target_merged_payload = merged
            background_overview = overview
        else:
            input_payload = merge_payload(background, base)
            target_base_payload = merge_payload(background, base)
            target_teacher_payload = merge_payload(background, complete)
            target_completion_payload = merge_payload(background, predicted)
            target_merged_payload = merge_payload(background, merged)
            background_overview = render_view(background, target_view, device)
        input_reconstruction = render_view(input_payload, input_view, device)
        target_reconstruction = render_view(target_base_payload, target_view, device)
        target_teacher = render_view(target_teacher_payload, target_view, device)
        target_completion = render_view(target_completion_payload, target_view, device)
        target_merged = render_view(target_merged_payload, target_view, device)
        values = {
            "input_reconstruction": metrics(input_reconstruction, input_gt),
            "target_reconstruction": metrics(target_reconstruction, target_gt),
            "target_teacher": metrics(target_teacher, target_gt),
            "target_merged": metrics(target_merged, target_gt),
            "target_reconstruction_object": metrics(target_reconstruction, target_gt, target_mask),
            "target_teacher_object": metrics(target_teacher, target_gt, target_mask),
            "target_merged_object": metrics(target_merged, target_gt, target_mask),
        }
        if background is None:
            input_reconstruction_display = composite_real_background(
                input_reconstruction, input_gt, input_mask
            )
            target_reconstruction_display = composite_real_background(
                target_reconstruction, target_gt, target_mask
            )
            target_teacher_display = composite_real_background(
                target_teacher, target_gt, target_mask
            )
            target_completion_display = composite_real_background(
                target_completion, target_gt, target_mask
            )
            target_merged_display = composite_real_background(
                target_merged, target_gt, target_mask
            )
        else:
            # These are direct full-scene 3DGS renders. No target image pixel
            # is copied into any reconstruction/completion panel.
            input_reconstruction_display = input_reconstruction
            target_reconstruction_display = target_reconstruction
            target_teacher_display = target_teacher
            target_completion_display = target_completion
            target_merged_display = target_merged

        panels = [
            ("1. Input GT", input_gt), ("2. Target GT", target_gt),
            (("3. Target-view scene background 3DGS" if background is not None else
              "3. Reconstruction overview\n(input-visible Teacher base)"), background_overview),
            (("4. Input reconstruction\nbackground + visible foreground 3DGS" if background is not None else
              "4. Input reconstruction\nGT background (display only)"), input_reconstruction_display),
            (f"5. Target reconstruction\nMasked PSNR {values['target_reconstruction_object']['psnr']:.2f}", target_reconstruction_display),
            (f"6. Target Teacher GT\nMasked PSNR {values['target_teacher_object']['psnr']:.2f}", target_teacher_display),
            (("7. Target background + completion-only 3DGS" if background is not None else
              "7. Target completion only\nGT background (display only)"), target_completion_display),
            (f"8. Target reconstruction + completion\nMasked PSNR {values['target_merged_object']['psnr']:.2f}", target_merged_display),
        ]
        figure, axes = plt.subplots(2, 4, figsize=(16, 8.8))
        for axis, (title, image) in zip(axes.flat, panels):
            axis.imshow(image.detach().cpu().numpy())
            axis.set_title(title, fontsize=11)
            axis.axis("off")
        figure.suptitle(
            f"{rank_name} | {scene} | K={k} | input frame {input_frame} | target frame {target_frame}\n"
            f"base={int((active & visible).sum())}, missing={int((active & ~visible).sum())}, "
            f"predicted={int(prediction['dense_valid_mask'].sum())}; "
            f"target object PSNR {values['target_reconstruction_object']['psnr']:.2f} → "
            f"{values['target_merged_object']['psnr']:.2f}", fontsize=12,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        filename = f"{rank_name}_{scene}_K{k}_real_view_8panel.png"
        figure.savefig(args.output / filename, dpi=180)
        plt.close(figure)
        manifest.append({
            "rank": rank_name, "scene": scene, "condition_count": k,
            "input_frame": input_frame, "target_frame": target_frame,
            "base_count": int((active & visible).sum()),
            "missing_count": int((active & ~visible).sum()),
            "predicted_count": int(prediction["dense_valid_mask"].sum()),
            "background_gaussian_count": background_count,
            "file": filename, "metrics": values,
        })
        print(f"[real-view {rank_name}] {scene} -> {filename}", flush=True)

    (args.output / "real_view_summary.json").write_text(json.dumps({
        "protocol": "internal_validation_only", "test_split_accessed": False,
        "checkpoint_step": int(checkpoint["step"]), "panels": manifest,
        "important_note": "Base reconstruction is the input-visible Teacher subset, not VGGT-G output.",
        "background_note": (
            "All reconstruction/completion panels are direct renders of the untruncated full-scene Teacher background 3DGS plus the indicated foreground pools; no GT image background is composited. Metrics use the target object mask."
            if args.use_full_scene_background else
            "Rendered foreground is composited over GT background for display only; all reported object metrics use the target object mask on the raw render."
        ),
    }, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
