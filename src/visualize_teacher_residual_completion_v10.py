#!/usr/bin/env python3
"""Render internal-validation residual completion panels for v10.

This is deliberately validation-only and never opens the sealed blind split.
The panels show the canonical Gaussian-space task actually trained by v10:
visible Teacher base, missing Teacher target, predicted missing set, complete
Teacher, base+prediction, and their RGB error.
"""

from __future__ import annotations

import argparse
import json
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
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--size", type=int, default=256)
    return parser.parse_args()


def effective_opacity(opacity, raw_count):
    multiplicity = float(raw_count) / max(1, opacity.shape[0])
    return 1.0 - torch.pow(
        1.0 - opacity[:, 0].float().clamp(1e-5, 1.0 - 1e-5), multiplicity
    )


def gaussian_payload(features, quaternion, raw_count):
    return {
        "xyz": features[:, :3].float(),
        "scale": torch.exp(features[:, 3:6].float()).clamp(1e-5, 2.0),
        "opacity": effective_opacity(features[:, 6:7], raw_count),
        "rgb": features[:, 7:10].float().clamp(0, 1),
        "quaternion": quaternion.float(),
    }


def predicted_payload(prediction):
    valid = prediction["dense_valid_mask"][0]
    return {
        "xyz": prediction["dense_xyz"][0, valid].float(),
        "scale": torch.exp(prediction["dense_log_scale"][0, valid].float()).clamp(1e-5, 2.0),
        "opacity": prediction["dense_opacity"][0, valid, 0].float().clamp(1e-5, 1 - 1e-5),
        "rgb": prediction["dense_rgb"][0, valid].float().clamp(0, 1),
        "quaternion": prediction["dense_quaternion"][0, valid].float(),
    }


def merge_payload(*payloads):
    return {
        key: torch.cat([payload[key] for payload in payloads], dim=0)
        for key in payloads[0]
    }


def render_payload(payload, viewmats, intrinsics, size):
    rgb, alpha, _ = rasterization(
        means=payload["xyz"],
        quats=payload["quaternion"],
        scales=payload["scale"],
        opacities=payload["opacity"],
        colors=payload["rgb"],
        viewmats=viewmats,
        Ks=intrinsics,
        width=size,
        height=size,
        sh_degree=None,
        near_plane=0.01,
        far_plane=20.0,
    )
    rgb = rgb[..., :3].clamp(0, 1)
    alpha = alpha.clamp(0, 1)
    return (rgb + (1.0 - alpha)).clamp(0, 1), alpha


def image_metrics(prediction, target):
    mse = (prediction - target).square().mean().clamp_min(1e-12)
    dssim = image_dssim(prediction, target)
    return {
        "psnr": float(-10.0 * torch.log10(mse)),
        "ssim": float(1.0 - 2.0 * dssim),
        "l1": float((prediction - target).abs().mean()),
    }


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    validation = json.loads(args.validation.read_text())
    rows = validation["rows"]
    ranked = sorted(rows, key=lambda row: row["dense_chamfer"])
    selected_rows = [ranked[0], ranked[len(ranked) // 2], ranked[-1]]
    extreme = max(rows, key=lambda row: row["dense_count_ratio"])
    if extreme["scene"] not in {row["scene"] for row in selected_rows}:
        selected_rows.append(extreme)
    selected_names = {row["scene"] for row in selected_rows}

    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    all_records = protocol["validation_scenes"]
    record_index = {
        record["sequence_name"]: index for index, record in enumerate(all_records)
    }
    records = {
        record["sequence_name"]: record
        for record in all_records
        if record["sequence_name"] in selected_names
    }
    dataset = TeacherDataset(args.uco3d_root, list(records.values()))
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = build_model(config, device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    viewmats, intrinsics = canonical_cameras(device, torch.float32, args.size)
    condition_counts = [int(value) for value in config["condition_counts"]]
    manifest = []

    for rank_name, row in zip(("best", "median", "worst", "count_failure"), selected_rows):
        scene = row["scene"]
        original_index = record_index[scene]
        k = condition_counts[original_index % len(condition_counts)]
        splats, cameras = dataset.load_with_condition_cameras(records[scene], k)
        visibility = projected_center_visibility(
            splats, cameras, int(config["visibility_render_size"]), device,
            cell_size=int(config["visibility_cell_size"]),
        )
        teacher = prepare_residual_teacher(
            splats, visibility.any(dim=0), int(config["teacher_points"]), device
        )
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            prediction = model(teacher["base"]["features"][None])

        base = gaussian_payload(
            teacher["base"]["features"], teacher["base"]["quaternion"],
            teacher["base_raw_count"],
        )
        missing = gaussian_payload(
            teacher["residual"]["features"], teacher["residual"]["quaternion"],
            teacher["residual_raw_count"],
        )
        predicted = predicted_payload(prediction)
        full_gt = merge_payload(base, missing)
        merged = merge_payload(base, predicted)
        renders = {}
        for name, payload in (
            ("Visible base", base), ("Missing Teacher GT", missing),
            ("Predicted completion", predicted), ("Complete Teacher GT", full_gt),
            ("Base + completion", merged),
        ):
            renders[name] = render_payload(payload, viewmats, intrinsics, args.size)
        missing_metrics = image_metrics(
            renders["Predicted completion"][0], renders["Missing Teacher GT"][0]
        )
        merged_metrics = image_metrics(
            renders["Base + completion"][0], renders["Complete Teacher GT"][0]
        )

        figure, axes = plt.subplots(3, 6, figsize=(18, 9.2))
        names = list(renders)
        view_names = ("XY/front", "XZ/top", "YZ/side")
        for view_index in range(3):
            for column, name in enumerate(names):
                axes[view_index, column].imshow(
                    renders[name][0][view_index].detach().cpu().numpy()
                )
                axes[view_index, column].set_title(
                    f"{name}\n{view_names[view_index]}", fontsize=9
                )
                axes[view_index, column].axis("off")
            error = (
                renders["Base + completion"][0][view_index]
                - renders["Complete Teacher GT"][0][view_index]
            ).abs().mean(dim=-1)
            axes[view_index, 5].imshow(error.detach().cpu().numpy(), cmap="magma", vmin=0, vmax=0.35)
            axes[view_index, 5].set_title(f"Merged RGB error\n{view_names[view_index]}", fontsize=9)
            axes[view_index, 5].axis("off")
        figure.suptitle(
            f"{rank_name} | {scene} | K={k} | base={teacher['base_raw_count']} "
            f"missing={teacher['residual_raw_count']} pred={int(prediction['dense_valid_mask'].sum())}\n"
            f"3D dense Chamfer={row['dense_chamfer']:.4f}; merged canonical "
            f"PSNR={merged_metrics['psnr']:.2f} SSIM={merged_metrics['ssim']:.4f}",
            fontsize=12,
        )
        figure.tight_layout(rect=(0, 0, 1, 0.94))
        filename = f"{rank_name}_{scene}_K{k}_completion_panel.png"
        figure.savefig(args.output / filename, dpi=170)
        plt.close(figure)
        manifest.append({
            "rank": rank_name,
            "scene": scene,
            "condition_count": k,
            "file": filename,
            "base_raw_count": teacher["base_raw_count"],
            "missing_raw_count": teacher["residual_raw_count"],
            "predicted_count": int(prediction["dense_valid_mask"].sum()),
            "validation_metrics": row,
            "canonical_missing_render": missing_metrics,
            "canonical_merged_render": merged_metrics,
        })
        print(f"[visual {rank_name}] {scene} -> {filename}", flush=True)

    (args.output / "visualization_summary.json").write_text(
        json.dumps({
            "protocol": "internal_validation_only",
            "test_split_accessed": False,
            "checkpoint_step": int(checkpoint["step"]),
            "panels": manifest,
        }, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
