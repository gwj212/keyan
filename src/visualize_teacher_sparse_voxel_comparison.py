#!/usr/bin/env python3
"""Compare free-query Teacher decoders with the local-anchor sparse-voxel decoder.

The script is validation-only.  It never opens the sealed blind manifest.  It
recomputes a common set of geometry diagnostics from model predictions and
writes publication-friendly XY/XZ/YZ projections for representative scenes.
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

from teacher_latent_transformer import TeacherLatentTransformer
from teacher_sparse_voxel_transformer import TeacherSparseVoxelTransformer
from train_teacher_latent_autoencoder import (
    TeacherDataset,
    prepare_teacher as prepare_free_teacher,
)
from train_teacher_sparse_voxel_autoencoder import (
    prepare_teacher as prepare_sparse_teacher,
)
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--free-config", type=Path, required=True)
    parser.add_argument("--sparse-config", type=Path, required=True)
    parser.add_argument("--random-checkpoint", type=Path, required=True)
    parser.add_argument("--pointmae-checkpoint", type=Path, required=True)
    parser.add_argument("--sparse-checkpoint", type=Path, required=True)
    parser.add_argument("--random-validation", type=Path, required=True)
    parser.add_argument("--pointmae-validation", type=Path, required=True)
    parser.add_argument("--sparse-validation", type=Path, required=True)
    parser.add_argument("--random-trace", type=Path, required=True)
    parser.add_argument("--pointmae-trace", type=Path, required=True)
    parser.add_argument("--sparse-trace", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def build_free_model(config, checkpoint_path, device):
    model = TeacherLatentTransformer(
        point_feature_dim=10,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        output_queries=int(config["output_queries"]),
        heads=int(config["heads"]),
        latent_depth=int(config["latent_depth"]),
        decoder_depth=int(config["decoder_depth"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["teacher_latent_transformer"])
    return model.eval()


def build_sparse_model(config, checkpoint_path, device):
    model = TeacherSparseVoxelTransformer(
        point_feature_dim=13,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        grid_resolution=int(config["grid_resolution"]),
        grid_extent=float(config["grid_extent"]),
        heads=int(config["heads"]),
        latent_depth=int(config["latent_depth"]),
        decoder_depth=int(config["decoder_depth"]),
    ).to(device)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    return model.eval()


def nearest_distances(source: torch.Tensor, target: torch.Tensor, chunk=1024):
    chunks = []
    for start in range(0, source.shape[0], chunk):
        distance = torch.cdist(source[start : start + chunk].float(), target.float())
        chunks.append(distance.min(dim=1).values)
    return torch.cat(chunks)


def common_geometry_metrics(pred_xyz, teacher_xyz):
    pred_to_teacher = nearest_distances(pred_xyz, teacher_xyz)
    teacher_to_pred = nearest_distances(teacher_xyz, pred_xyz)
    pred_radius = torch.linalg.vector_norm(pred_xyz, dim=1)
    teacher_radius = torch.linalg.vector_norm(teacher_xyz, dim=1)
    pred_extent = pred_xyz.quantile(0.95, dim=0) - pred_xyz.quantile(0.05, dim=0)
    teacher_extent = teacher_xyz.quantile(0.95, dim=0) - teacher_xyz.quantile(0.05, dim=0)
    return {
        "common_chamfer": float(pred_to_teacher.mean() + teacher_to_pred.mean()),
        "teacher_coverage_p95": float(torch.quantile(teacher_to_pred, 0.95)),
        "prediction_precision_p95": float(torch.quantile(pred_to_teacher, 0.95)),
        "central_fraction_r025": float((pred_radius < 0.25).float().mean()),
        "teacher_central_fraction_r025": float((teacher_radius < 0.25).float().mean()),
        "radial_median": float(pred_radius.median()),
        "teacher_radial_median": float(teacher_radius.median()),
        "extent_ratio_mean": float((pred_extent / teacher_extent.clamp_min(1e-6)).mean()),
        "point_count": int(pred_xyz.shape[0]),
        "teacher_point_count": int(teacher_xyz.shape[0]),
    }


def scatter_projection(axis, xyz, rgb, opacity, dimensions, title):
    xyz = np.asarray(xyz)
    rgb = np.asarray(rgb)
    opacity = np.asarray(opacity)
    order = np.argsort(xyz[:, dimensions[1]])
    colors = np.concatenate(
        (rgb[order], np.clip(opacity[order], 0.08, 0.82)[:, None]), axis=1
    )
    axis.scatter(
        xyz[order, dimensions[0]], xyz[order, dimensions[1]],
        c=colors, s=1.4, linewidths=0, rasterized=True,
    )
    axis.set_xlim(-1.55, 1.55)
    axis.set_ylim(-1.55, 1.55)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_title(title, fontsize=8)


def free_arrays(prediction):
    return (
        prediction["xyz"][0].float(),
        prediction["rgb"][0].float(),
        prediction["opacity"][0, :, 0].float(),
    )


def sparse_arrays(prediction):
    mask = prediction["occupancy_logits"][0].float() > 0.0
    if int(mask.sum()) < 32:
        mask = torch.zeros_like(mask)
        mask[torch.topk(prediction["occupancy_logits"][0].float(), 32).indices] = True
    return (
        prediction["xyz"][0, mask].float(),
        prediction["rgb"][0, mask].float(),
        prediction["opacity"][0, mask, 0].float(),
    )


def teacher_arrays(teacher):
    return teacher["xyz"].float(), teacher["rgb"].float(), teacher["opacity"][:, 0].float()


def tensor_payload(payload):
    return tuple(value.detach().cpu().numpy() for value in payload)


def rolling_mean(values, window=200):
    values = np.asarray(values, dtype=np.float64)
    if len(values) < window:
        return np.arange(len(values)), values
    kernel = np.ones(window, dtype=np.float64) / window
    return np.arange(window - 1, len(values)), np.convolve(values, kernel, mode="valid")


def training_figure(args):
    traces = {
        "Free query": json.loads(args.random_trace.read_text()),
        "Point-MAE": json.loads(args.pointmae_trace.read_text()),
        "Sparse voxel": json.loads(args.sparse_trace.read_text()),
    }
    figure, axes = plt.subplots(1, 3, figsize=(13.2, 3.7))
    for label, rows in traces.items():
        chamfer_key = "chamfer" if label == "Sparse voxel" else "chamfer_l2"
        p95_key = "coverage_p95" if label == "Sparse voxel" else "teacher_coverage_p95"
        for axis, key in zip(axes[:2], (chamfer_key, p95_key)):
            x, y = rolling_mean([row[key] for row in rows if key in row])
            axis.plot(x + 1, y, label=label, linewidth=1.3)
    sparse_rows = traces["Sparse voxel"]
    x, y = rolling_mean([row["occupancy_iou"] for row in sparse_rows])
    axes[2].plot(x + 1, y, label="Sparse voxel", color="#2ca02c", linewidth=1.3)
    axes[0].set_title("Training Chamfer (200-step mean)")
    axes[1].set_title("Teacher coverage P95 (200-step mean)")
    axes[2].set_title("Sparse occupancy IoU (200-step mean)")
    for axis in axes:
        axis.set_xlabel("Step")
        axis.grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(args.output / "training_curves_three_methods.png", dpi=180)
    plt.close(figure)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    free_config = json.loads(args.free_config.read_text())
    sparse_config = json.loads(args.sparse_config.read_text())
    sparse_rows = {
        row["scene"]: row for row in json.loads(args.sparse_validation.read_text())["rows"]
    }
    random_rows = {
        row["scene"]: row for row in json.loads(args.random_validation.read_text())["rows"]
    }
    pointmae_rows = {
        row["scene"]: row for row in json.loads(args.pointmae_validation.read_text())["rows"]
    }
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed blind split guard is not active")
    common = sorted(sparse_rows.keys() & random_rows.keys() & pointmae_rows.keys())
    records = {
        record["sequence_name"]: record
        for record in protocol["validation_scenes"]
        if record["sequence_name"] in common
    }
    dataset = TeacherDataset(args.uco3d_root, list(records.values()))
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    random_model = build_free_model(free_config, args.random_checkpoint, device)
    pointmae_model = build_free_model(free_config, args.pointmae_checkpoint, device)
    sparse_model = build_sparse_model(sparse_config, args.sparse_checkpoint, device)

    scene_payloads = {}
    metric_rows = []
    with torch.no_grad():
        for index, scene in enumerate(common, 1):
            splats = dataset.load(records[scene])
            free_prepared = prepare_free_teacher(
                splats, int(free_config["input_points"]),
                int(free_config["output_queries"]), device,
            )
            sparse_teacher = prepare_sparse_teacher(
                splats, int(sparse_config["teacher_points"]), device
            )
            if free_prepared is None or sparse_teacher is None:
                continue
            source, _, _, _ = free_prepared
            with torch.autocast(device_type="cuda", dtype=dtype):
                random_prediction = random_model(source[None])
                pointmae_prediction = pointmae_model(source[None])
                sparse_prediction = sparse_model(sparse_teacher["features"][None])
            payloads = {
                "teacher": teacher_arrays(sparse_teacher),
                "free_query": free_arrays(random_prediction),
                "pointmae": free_arrays(pointmae_prediction),
                "sparse_voxel": sparse_arrays(sparse_prediction),
            }
            teacher_xyz = payloads["teacher"][0]
            row = {"scene": scene, "models": {}}
            for label in ("free_query", "pointmae", "sparse_voxel"):
                row["models"][label] = common_geometry_metrics(payloads[label][0], teacher_xyz)
            row["sparse_native"] = sparse_rows[scene]
            metric_rows.append(row)
            scene_payloads[scene] = {
                key: tensor_payload(value) for key, value in payloads.items()
            }
            print(f"[compare {index}/{len(common)}] {scene}", flush=True)

    def aggregate_model(label):
        keys = metric_rows[0]["models"][label].keys()
        return {
            key: float(np.mean([row["models"][label][key] for row in metric_rows]))
            for key in keys
        }

    aggregates = {label: aggregate_model(label) for label in ("free_query", "pointmae", "sparse_voxel")}
    ranking = sorted(metric_rows, key=lambda row: row["models"]["sparse_voxel"]["common_chamfer"])
    selected = []
    for row in (ranking[0], ranking[len(ranking) // 2], ranking[-1],
                min(metric_rows, key=lambda item: item["sparse_native"]["occupancy_iou"])):
        if row["scene"] not in selected:
            selected.append(row["scene"])

    manifest = []
    for scene in selected:
        payloads = scene_payloads[scene]
        metrics = next(row for row in metric_rows if row["scene"] == scene)
        figure, axes = plt.subplots(4, 3, figsize=(10.4, 12.5))
        projections = (((0, 1), "XY"), ((0, 2), "XZ"), ((1, 2), "YZ"))
        labels = (
            ("teacher", "Teacher"),
            ("free_query", "Free query"),
            ("pointmae", "Point-MAE"),
            ("sparse_voxel", "Sparse voxel"),
        )
        for row_index, (key, name) in enumerate(labels):
            payload = payloads[key]
            if key == "teacher":
                subtitle = f"{name} | N={len(payload[0])}"
            else:
                values = metrics["models"][key]
                subtitle = (
                    f"{name} | C={values['common_chamfer']:.3f} "
                    f"P95={values['teacher_coverage_p95']:.3f} N={values['point_count']}"
                )
            for column, (dimensions, projection_name) in enumerate(projections):
                scatter_projection(
                    axes[row_index, column], *payload, dimensions,
                    f"{subtitle} | {projection_name}",
                )
        figure.suptitle(f"uCO3D validation {scene}: Teacher Gaussian geometry", fontsize=12)
        figure.tight_layout()
        filename = f"{scene}_teacher_free_pointmae_sparse.png"
        figure.savefig(args.output / filename, dpi=190)
        plt.close(figure)
        manifest.append({"scene": scene, "file": filename, **metrics})

    training_figure(args)
    report = {
        "protocol": "internal_validation_only",
        "test_split_accessed": False,
        "scene_count": len(metric_rows),
        "common_metric_aggregates": aggregates,
        "native_sparse_aggregate": json.loads(args.sparse_validation.read_text())["aggregate"],
        "selected_visualizations": manifest,
        "per_scene": metric_rows,
        "render_note": (
            "The sparse model predicts complete Gaussian attributes, but this gate normalizes "
            "each Teacher object by a median center and P95 radius and does not preserve a "
            "camera-conditioned image decoder. Projection comparisons are therefore valid; "
            "photometric camera renders are deferred until center/radius inversion and the "
            "target-camera contract are integrated and verified."
        ),
    }
    (args.output / "comparison_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / "visualization_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
