#!/usr/bin/env python3
"""Export read-only diagnostics for the hierarchical Teacher Gaussian gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from teacher_hierarchical_surface_transformer import TeacherHierarchicalSurfaceTransformer
from train_teacher_hierarchical_surface_autoencoder import build_model
from train_teacher_latent_autoencoder import TeacherDataset, choose_records
from train_teacher_sparse_voxel_autoencoder import prepare_teacher, voxel_targets
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def exact_features(features: torch.Tensor, count: int) -> torch.Tensor:
    if features.shape[0] < count:
        repeats = (count + features.shape[0] - 1) // features.shape[0]
        return features.repeat(repeats, 1)[:count]
    if features.shape[0] > count:
        selection = torch.linspace(0, features.shape[0] - 1, count).round().long()
        return features[selection]
    return features


def window_mean(rows, start, end, keys):
    selected = [row for row in rows if start <= int(row["step"]) <= end]
    return {
        key: float(np.mean([row[key] for row in selected]))
        for key in keys
    }


def scatter_projection(axis, xyz, rgb, dims, title, extent):
    if xyz.shape[0] > 2500:
        pick = np.linspace(0, xyz.shape[0] - 1, 2500).round().astype(int)
        xyz, rgb = xyz[pick], rgb[pick]
    axis.scatter(
        xyz[:, dims[0]], xyz[:, dims[1]], s=6, c=np.clip(rgb, 0, 1),
        alpha=0.72, linewidths=0,
    )
    axis.set_xlim(-extent, extent)
    axis.set_ylim(-extent, extent)
    axis.set_aspect("equal", adjustable="box")
    axis.set_title(title, fontsize=10)
    axis.grid(alpha=0.12)
    axis.set_xticks([])
    axis.set_yticks([])


def spatial_metrics(prediction, targets, config):
    resolution = int(config["coarse_resolution"]) * int(config["children_per_axis"])
    extent = float(config["grid_extent"])
    count = int(prediction["predicted_count"][0].round().clamp(32, resolution ** 3))
    selected = torch.topk(prediction["occupancy_logits"][0].float(), count).indices
    pred_xyz = prediction["xyz"][0, selected].float()
    target_index = torch.nonzero(targets["occupancy"], as_tuple=False)[:, 0].to(pred_xyz.device)
    target_xyz = targets["xyz"][target_index.cpu()].to(pred_xyz.device).float()
    coordinates = torch.floor(
        (pred_xyz + extent) / (2.0 * extent) * resolution
    ).long().clamp(0, resolution - 1)
    linear = (
        coordinates[:, 0] * resolution * resolution
        + coordinates[:, 1] * resolution
        + coordinates[:, 2]
    )
    pred_occupancy = torch.zeros(resolution ** 3, dtype=torch.bool, device=pred_xyz.device)
    pred_occupancy[linear] = True
    truth = targets["occupancy"].to(pred_xyz.device)
    intersection = (pred_occupancy & truth).sum().float()
    union = (pred_occupancy | truth).sum().clamp_min(1).float()
    distance = torch.cdist(pred_xyz, target_xyz)
    pred_nearest, pred_match = distance.min(dim=1)
    target_nearest = distance.min(dim=0).values
    target_rgb = targets["rgb"][target_index.cpu()].to(pred_xyz.device).float()
    target_scale = targets["log_scale"][target_index.cpu()].to(pred_xyz.device).float()
    target_opacity = targets["opacity"][target_index.cpu()].to(pred_xyz.device).float()
    return {
        "spatial_occupancy_iou": float(intersection / union),
        "spatial_chamfer": float(pred_nearest.mean() + target_nearest.mean()),
        "spatial_coverage_p95": float(torch.quantile(target_nearest, 0.95)),
        "spatial_precision_p95": float(torch.quantile(pred_nearest, 0.95)),
        "nearest_color_l1": float(
            torch.nn.functional.l1_loss(
                prediction["rgb"][0, selected].float(), target_rgb[pred_match]
            )
        ),
        "nearest_scale_l1": float(
            torch.nn.functional.l1_loss(
                prediction["log_scale"][0, selected].float(), target_scale[pred_match]
            )
        ),
        "nearest_opacity_l1": float(
            torch.nn.functional.l1_loss(
                prediction["opacity"][0, selected].float(), target_opacity[pred_match]
            )
        ),
        "predicted_count": count,
        "teacher_count": int(target_index.numel()),
        "count_ratio": count / max(1, int(target_index.numel())),
    }


def export_scene(model, dataset, record, metrics, config, output, label, device):
    teacher = prepare_teacher(
        dataset.load(record), int(config["teacher_points"]), torch.device("cpu")
    )
    if teacher is None:
        raise RuntimeError(f"Teacher unavailable: {record['sequence_name']}")
    resolution = int(config["coarse_resolution"]) * int(config["children_per_axis"])
    targets = voxel_targets(teacher, resolution, float(config["grid_extent"]))
    features = exact_features(teacher["features"], int(config["teacher_points"]))
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prediction = model(features[None].to(device))
    count = int(prediction["predicted_count"][0].round().clamp(32, resolution ** 3))
    selected = torch.topk(prediction["occupancy_logits"][0], count).indices
    target_index = torch.nonzero(targets["occupancy"], as_tuple=False)[:, 0]
    teacher_xyz = targets["xyz"][target_index].cpu().numpy()
    teacher_rgb = targets["rgb"][target_index].cpu().numpy()
    predicted_xyz = prediction["xyz"][0, selected].float().cpu().numpy()
    predicted_rgb = prediction["rgb"][0, selected].float().cpu().numpy()

    views = [((0, 1), "XY"), ((0, 2), "XZ"), ((1, 2), "YZ")]
    figure, axes = plt.subplots(2, 3, figsize=(13.5, 8.6), constrained_layout=True)
    extent = float(config["grid_extent"])
    for column, (dims, name) in enumerate(views):
        scatter_projection(
            axes[0, column], teacher_xyz, teacher_rgb, dims,
            f"Teacher occupied voxels · {name} · n={len(teacher_xyz)}", extent,
        )
        scatter_projection(
            axes[1, column], predicted_xyz, predicted_rgb, dims,
            f"Predicted active Gaussians · {name} · n={len(predicted_xyz)}", extent,
        )
    figure.suptitle(
        f"{label}: {record['sequence_name']}\n"
        f"IoU={metrics['occupancy_iou']:.3f}  Chamfer={metrics['chamfer']:.3f}  "
        f"coverage95={metrics['coverage_p95']:.3f}  precision95={metrics['precision_p95']:.3f}  "
        f"count ratio={metrics['count_ratio']:.3f}",
        fontsize=13,
    )
    path = output / f"{label}_{record['sequence_name']}_teacher_vs_prediction.png"
    figure.savefig(path, dpi=170)
    plt.close(figure)
    return path.name


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.run / "config.json").read_text())
    validation = json.loads((args.run / "paired_validation.json").read_text())
    trace = json.loads((args.run / "train_trace.json").read_text())
    checkpoint = torch.load(args.run / "last.pt", map_location="cpu", weights_only=False)

    keys = ["loss", "occupancy_iou", "chamfer", "coverage_p95", "precision_p95", "count_ratio"]
    windows = {
        "steps_1_300": window_mean(trace, 1, 300, keys),
        "steps_1201_1500": window_mean(trace, 1201, 1500, keys),
        "steps_2701_3000": window_mean(trace, 2701, 3000, keys),
    }

    steps = np.asarray([row["step"] for row in trace])
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    series = [
        ("loss", "Total training loss", False),
        ("occupancy_iou", "Occupancy IoU", False),
        ("chamfer", "Symmetric Chamfer", True),
        ("count_ratio", "Predicted / Teacher count", False),
    ]
    width = 75
    kernel = np.ones(width) / width
    for axis, (key, title, lower_better) in zip(axes.flat, series):
        values = np.asarray([row[key] for row in trace], dtype=np.float64)
        smooth = np.convolve(values, kernel, mode="valid")
        axis.plot(steps, values, color="#9bb8d3", alpha=0.18, linewidth=0.7)
        axis.plot(steps[width - 1 :], smooth, color="#155b8a", linewidth=2)
        if key == "count_ratio":
            axis.axhline(1.0, color="#b33a3a", linestyle="--", linewidth=1)
        axis.set_title(title + (" (lower is better)" if lower_better else ""))
        axis.set_xlabel("optimizer step")
        axis.grid(alpha=0.2)
    curve_name = "training_curves_v5.png"
    figure.savefig(args.output / curve_name, dpi=170)
    plt.close(figure)

    rows = validation["rows"]
    ordered = sorted(rows, key=lambda row: row["occupancy_iou"])
    selected_rows = {
        "worst_iou": ordered[0],
        "median_iou": ordered[len(ordered) // 2],
        "best_iou": ordered[-1],
        "worst_chamfer": max(rows, key=lambda row: row["chamfer"]),
    }
    protocol = load_uco3d_protocol(args.protocol_dir)
    records = choose_records(protocol["validation_scenes"], int(config["validation_scenes"]))
    record_by_scene = {row["sequence_name"]: row for row in records}
    dataset = TeacherDataset(args.uco3d_root, records)
    device = torch.device("cuda:0")
    model = build_model(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    spatial_rows = []
    for record in records:
        teacher = prepare_teacher(
            dataset.load(record), int(config["teacher_points"]), torch.device("cpu")
        )
        if teacher is None:
            continue
        resolution = int(config["coarse_resolution"]) * int(config["children_per_axis"])
        targets = voxel_targets(teacher, resolution, float(config["grid_extent"]))
        features = exact_features(teacher["features"], int(config["teacher_points"]))
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            prediction = model(features[None].to(device))
        spatial_rows.append({
            "scene": record["sequence_name"],
            **spatial_metrics(prediction, targets, config),
        })
    spatial_keys = [key for key, value in spatial_rows[0].items() if isinstance(value, (int, float))]
    spatial_aggregate = {
        key: float(np.mean([row[key] for row in spatial_rows]))
        for key in spatial_keys
    }
    scene_images = {}
    for label, row in selected_rows.items():
        scene_images[label] = export_scene(
            model, dataset, record_by_scene[row["scene"]], row, config,
            args.output, label, device,
        )

    probe = TeacherHierarchicalSurfaceTransformer(
        model_dim=int(config["model_dim"]), latent_tokens=int(config["latent_tokens"]),
        coarse_resolution=int(config["coarse_resolution"]),
        children_per_axis=int(config["children_per_axis"]), grid_extent=float(config["grid_extent"]),
        heads=int(config["heads"]), latent_depth=int(config["latent_depth"]),
        decoder_depth=int(config["decoder_depth"]),
    )
    resolution = probe.fine_resolution
    extent = probe.grid_extent
    half = (2 * extent / resolution) / 2
    axis = torch.linspace(-extent + half, extent - half, resolution)
    global_centers = torch.stack(torch.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    mismatch = torch.linalg.vector_norm(probe.fine_centers.cpu() - global_centers, dim=1)
    layout = {
        "exact_fraction": float((mismatch < 1e-7).float().mean()),
        "mean_center_mismatch": float(mismatch.mean()),
        "median_center_mismatch": float(mismatch.median()),
        "p95_center_mismatch": float(torch.quantile(mismatch, 0.95)),
        "max_center_mismatch": float(mismatch.max()),
    }
    report = {
        "run": str(args.run),
        "test_split_accessed": False,
        "aggregate": validation["aggregate"],
        "corrected_spatial_aggregate": spatial_aggregate,
        "corrected_spatial_rows": spatial_rows,
        "training_windows": windows,
        "hierarchical_to_global_index_layout": layout,
        "selected_scenes": selected_rows,
        "images": {"training_curves": curve_name, **scene_images},
    }
    (args.output / "diagnostic_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
