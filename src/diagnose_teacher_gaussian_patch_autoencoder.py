#!/usr/bin/env python3
"""Mechanism diagnostics for the complete Teacher Gaussian autoencoder."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from evaluate_teacher_gaussian_patch_autoencoder import make_model, render_splats
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "validation"), default="validation")
    parser.add_argument("--max-scenes", type=int, default=30)
    return parser.parse_args()


def summarize(rows):
    keys = [key for key, value in rows[0].items() if isinstance(value, float)]
    result = {}
    for key in keys:
        values = np.asarray([row[key] for row in rows], dtype=np.float64)
        result[key] = {
            "mean": float(values.mean()),
            "median": float(np.median(values)),
            "p10": float(np.quantile(values, 0.1)),
            "p90": float(np.quantile(values, 0.9)),
        }
    return result


def main():
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    selected = json.loads((args.run_dir / "selected_protocol_records.json").read_text())
    names = selected[args.split][: int(args.max_scenes)]
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_name = {row["sequence_name"]: row for row in protocol[f"{args.split}_scenes"]}
    records = [by_name[name] for name in names]
    dataset = TeacherObjectDataset(
        args.uco3d_root, records, args.run_dir / "frozen_protocol_subset_lists.json"
    )
    device = torch.device("cuda:0")
    model = make_model(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = []
    latents = []
    patch_centers = []
    output_xyz = []
    with torch.no_grad():
        for index, record in enumerate(records):
            scene = record["sequence_name"]
            target = prepare_object(dataset.load(record), int(config["point_count"]))
            if target is None:
                raise RuntimeError(f"invalid selected scene {scene}")
            target = target[None].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = model(target)
            target_rgb, target_alpha, pred_rgb, pred_alpha = render_splats(
                prediction, target[0], 128
            )
            threshold = 0.10
            target_mask = target_alpha[..., 0] > threshold
            pred_mask = pred_alpha[..., 0] > threshold
            intersection = (target_mask & pred_mask).sum().float()
            union = (target_mask | pred_mask).sum().float().clamp_min(1)
            target_area = target_mask.sum().float().clamp_min(1)
            pred_area = pred_mask.sum().float()
            soft_intersection = torch.minimum(target_alpha, pred_alpha).sum()
            soft_union = torch.maximum(target_alpha, pred_alpha).sum().clamp_min(1e-6)
            target_std = target[0, :, :3].float().std(dim=0)
            pred_std = prediction["xyz"][0].float().std(dim=0)
            target_eigen = torch.linalg.eigvalsh(
                torch.cov(target[0, :, :3].float().T)
            ).clamp_min(1e-8)
            pred_eigen = torch.linalg.eigvalsh(
                torch.cov(prediction["xyz"][0].float().T)
            ).clamp_min(1e-8)
            row = {
                "scene": scene,
                "silhouette_iou_010": float(intersection / union),
                "soft_alpha_iou": float(soft_intersection / soft_union),
                "silhouette_area_ratio": float(pred_area / target_area),
                "target_alpha_mean": float(target_alpha.mean()),
                "pred_alpha_mean": float(pred_alpha.mean()),
                "opacity_mean": float(prediction["opacity"].mean()),
                "opacity_active_010": float((prediction["opacity"] > 0.10).float().mean()),
                "opacity_active_050": float((prediction["opacity"] > 0.50).float().mean()),
                "target_axis_std_mean": float(target_std.mean()),
                "pred_axis_std_mean": float(pred_std.mean()),
                "axis_std_relative_l1": float(
                    (pred_std - target_std).abs().div(target_std.clamp_min(1e-5)).mean()
                ),
                "covariance_eigen_log_l1": float(
                    (pred_eigen.log() - target_eigen.log()).abs().mean()
                ),
                "patch_radius_mean": float(prediction["patch_radii"].mean()),
                "patch_radius_std": float(prediction["patch_radii"].std()),
            }
            rows.append(row)
            latents.append(prediction["latent"][0].float().cpu())
            patch_centers.append(prediction["patch_centers"][0].float().cpu())
            output_xyz.append(prediction["xyz"][0].float().cpu())
            print(
                f"[diag {index+1}/{len(records)}] {scene} "
                f"iou={row['silhouette_iou_010']:.3f} area={row['silhouette_area_ratio']:.3f} "
                f"alpha={row['pred_alpha_mean']:.4f}/{row['target_alpha_mean']:.4f}",
                flush=True,
            )
    latent_stack = torch.stack(latents)
    center_stack = torch.stack(patch_centers)
    xyz_stack = torch.stack(output_xyz)
    scene_diversity = {
        "latent_feature_scene_std_mean": float(latent_stack.std(dim=0).mean()),
        "latent_scene_rms_from_mean": float(
            (latent_stack - latent_stack.mean(dim=0)).square().mean(dim=(1, 2)).sqrt().mean()
        ),
        "patch_center_scene_std_mean": float(center_stack.std(dim=0).mean()),
        "ordered_output_xyz_scene_std_mean": float(xyz_stack.std(dim=0).mean()),
    }
    # Directly test whether the decoder reacts to which scene latent it sees.
    if len(latent_stack) > 1:
        normal = model.decode(latent_stack[:8].to(device))["xyz"].float().cpu()
        permuted = model.decode(latent_stack[:8].roll(1, dims=0).to(device))["xyz"].float().cpu()
        scene_diversity["permuted_latent_ordered_xyz_rms"] = float(
            (normal - permuted).square().mean().sqrt()
        )
    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint["step"]),
        "split": args.split,
        "scene_count": len(rows),
        "aggregate": summarize(rows),
        "scene_diversity": scene_diversity,
        "rows": rows,
        "test_split_accessed": False,
    }
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print("[complete] " + json.dumps({"aggregate": payload["aggregate"], "scene_diversity": scene_diversity}))


if __name__ == "__main__":
    main()
