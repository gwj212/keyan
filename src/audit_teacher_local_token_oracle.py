#!/usr/bin/env python3
"""Audit whether balanced local surface tokens preserve Teacher topology."""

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

from evaluate_teacher_gaussian_patch_autoencoder import render_splats, save_panel
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from train_teacher_visibility_completion import stable_distance
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--configs", default="256x32,512x16,1024x8")
    return parser.parse_args()


@torch.no_grad()
def farthest_points(xyz: torch.Tensor, count: int) -> torch.Tensor:
    count = min(int(count), len(xyz))
    selected = torch.empty(count, dtype=torch.long, device=xyz.device)
    centroid = xyz.mean(dim=0, keepdim=True)
    farthest = torch.linalg.vector_norm(xyz - centroid, dim=1).argmax()
    nearest = torch.full((len(xyz),), float("inf"), device=xyz.device)
    for index in range(count):
        selected[index] = farthest
        distance = (xyz - xyz[farthest]).square().sum(dim=1)
        nearest = torch.minimum(nearest, distance)
        farthest = nearest.argmax()
    return selected


@torch.no_grad()
def local_farthest(xyz: torch.Tensor, count: int) -> torch.Tensor:
    if len(xyz) <= count:
        base = torch.arange(len(xyz), device=xyz.device)
        return base.repeat((count + len(base) - 1) // len(base))[:count]
    return farthest_points(xyz, count)


@torch.no_grad()
def tokenize_oracle(target: torch.Tensor, groups: int, slots: int):
    xyz = target[:, :3]
    center_indices = farthest_points(xyz, groups)
    centers = xyz[center_indices]
    assignment = stable_distance(xyz, centers).argmin(dim=1)
    selected_rows = []
    group_counts = []
    for group in range(groups):
        members = torch.nonzero(assignment == group, as_tuple=False)[:, 0]
        if members.numel() == 0:
            members = center_indices[group : group + 1]
        group_counts.append(int(members.numel()))
        local = local_farthest(xyz[members], slots)
        selected_rows.append(members[local])
    chosen = torch.cat(selected_rows)
    decoded = target[chosen]
    return decoded, centers, torch.tensor(group_counts, device=target.device)


@torch.no_grad()
def measure(decoded, target, centers, render_size=128):
    pred_pick = torch.linspace(0, len(decoded) - 1, 2048, device=decoded.device).round().long()
    target_pick = torch.linspace(0, len(target) - 1, 4096, device=target.device).round().long()
    distance = stable_distance(decoded[pred_pick, :3], target[target_pick, :3])
    pred_nearest = distance.min(dim=1).values
    target_nearest = distance.min(dim=0).values
    prediction = {
        "xyz": decoded[None, :, :3],
        "log_scale": decoded[None, :, 3:6],
        "opacity": decoded[None, :, 6:7],
        "rgb": decoded[None, :, 7:10],
        "quaternion": decoded[None, :, 10:14],
        "patch_centers": centers[None],
        "patch_radii": torch.zeros(1, len(centers), 1, device=decoded.device),
        "latent": torch.zeros(1, 1, 1, device=decoded.device),
    }
    target_rgb, target_alpha, pred_rgb, pred_alpha = render_splats(
        prediction, target, render_size
    )
    target_mask = target_alpha[..., 0] > 0.10
    pred_mask = pred_alpha[..., 0] > 0.10
    intersection = (target_mask & pred_mask).sum().float()
    union = (target_mask | pred_mask).sum().float().clamp_min(1)
    soft_intersection = torch.minimum(target_alpha, pred_alpha).sum()
    soft_union = torch.maximum(target_alpha, pred_alpha).sum().clamp_min(1e-6)
    return {
        "chamfer": float(pred_nearest.mean() + target_nearest.mean()),
        "precision_p95": float(torch.quantile(pred_nearest, 0.95)),
        "coverage_p95": float(torch.quantile(target_nearest, 0.95)),
        "render_rgb": float((target_rgb - pred_rgb).abs().mean()),
        "render_alpha": float((target_alpha - pred_alpha).abs().mean()),
        "silhouette_iou_010": float(intersection / union),
        "soft_alpha_iou": float(soft_intersection / soft_union),
        "silhouette_area_ratio": float(pred_mask.sum() / target_mask.sum().clamp_min(1)),
    }, prediction, (target_rgb, target_alpha, pred_rgb, pred_alpha)


def aggregate(rows):
    numeric = [key for key, value in rows[0].items() if isinstance(value, float)]
    return {
        key: {
            "mean": float(np.mean([row[key] for row in rows])),
            "median": float(np.median([row[key] for row in rows])),
            "p10": float(np.quantile([row[key] for row in rows], 0.1)),
            "p90": float(np.quantile([row[key] for row in rows], 0.9)),
        }
        for key in numeric
    }


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((args.run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [by_name[name] for name in selected["validation"]]
    dataset = TeacherObjectDataset(
        args.uco3d_root, records, args.run_dir / "frozen_protocol_subset_lists.json"
    )
    configurations = []
    for value in args.configs.split(","):
        groups, slots = (int(part) for part in value.lower().split("x"))
        if groups * slots != 8192:
            raise ValueError(f"configuration must emit 8192 splats: {value}")
        configurations.append((groups, slots))
    device = torch.device("cuda:0")
    all_results = {}
    visual_payload = {}
    for groups, slots in configurations:
        label = f"{groups}x{slots}"
        rows = []
        scenes = {}
        for index, record in enumerate(records):
            scene = record["sequence_name"]
            target = prepare_object(dataset.load(record), 8192)
            if target is None:
                raise RuntimeError(f"invalid selected scene: {scene}")
            target = target.to(device)
            decoded, centers, counts = tokenize_oracle(target, groups, slots)
            metrics, prediction, images = measure(decoded, target, centers)
            row = {
                "scene": scene,
                "group_count_min": float(counts.min()),
                "group_count_max": float(counts.max()),
                "group_count_std": float(counts.float().std()),
                **metrics,
            }
            rows.append(row)
            scenes[scene] = (target.cpu(), {k: v.cpu() for k, v in prediction.items()}, row)
            print(
                f"[oracle {label} {index+1}/{len(records)}] {scene} "
                f"ch={row['chamfer']:.4f} iou={row['silhouette_iou_010']:.3f} "
                f"soft={row['soft_alpha_iou']:.3f}", flush=True,
            )
        ordered = sorted(rows, key=lambda row: row["soft_alpha_iou"], reverse=True)
        picks = [0, len(ordered) // 2, len(ordered) - 1]
        if label == "512x16":
            for rank, row_index in enumerate(picks):
                row = ordered[row_index]
                scene = row["scene"]
                target, prediction, _ = scenes[scene]
                images = render_splats(
                    {key: value.to(device) for key, value in prediction.items()},
                    target.to(device), 256,
                )
                filename = (
                    f"{rank+1:02d}_{['best','median','worst'][rank]}_{scene}_"
                    f"iou{row['silhouette_iou_010']:.3f}_soft{row['soft_alpha_iou']:.3f}.png"
                )
                save_panel(args.output / filename, scene, label, row, images)
        all_results[label] = {"aggregate": aggregate(rows), "rows": rows}
    payload = {"configurations": all_results, "test_split_accessed": False}
    (args.output / "oracle_audit.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[complete] " + json.dumps({k: v["aggregate"] for k, v in all_results.items()}))


if __name__ == "__main__":
    main()
