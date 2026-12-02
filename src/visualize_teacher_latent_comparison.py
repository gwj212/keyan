#!/usr/bin/env python3
"""Visualize Teacher point sets and latent-decoder reconstructions."""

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
from train_teacher_latent_autoencoder import TeacherDataset, prepare_teacher
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--random-checkpoint", type=Path, required=True)
    parser.add_argument("--pointmae-checkpoint", type=Path, required=True)
    parser.add_argument("--random-validation", type=Path, required=True)
    parser.add_argument("--pointmae-validation", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def build_model(config, checkpoint_path, device):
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


def scatter_projection(axis, xyz, rgb, opacity, dimensions, title):
    order = np.argsort(xyz[:, dimensions[1]])
    xyz = xyz[order]; rgb = rgb[order]; opacity = opacity[order]
    colors = np.concatenate((rgb, np.clip(opacity, 0.10, 0.85)[:, None]), axis=1)
    axis.scatter(
        xyz[:, dimensions[0]], xyz[:, dimensions[1]],
        c=colors, s=2.0, linewidths=0, rasterized=True,
    )
    axis.set_xlim(-1.3, 1.3); axis.set_ylim(-1.3, 1.3)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([]); axis.set_yticks([])
    axis.set_title(title, fontsize=9)


def arrays(payload):
    return (
        payload["xyz"][0].float().cpu().numpy(),
        payload["rgb"][0].float().cpu().numpy(),
        payload["opacity"][0, :, 0].float().cpu().numpy(),
    )


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    random_rows = {
        row["scene"]: row
        for row in json.loads(args.random_validation.read_text())["rows"]
    }
    point_rows = {
        row["scene"]: row
        for row in json.loads(args.pointmae_validation.read_text())["rows"]
    }
    common = sorted(random_rows.keys() & point_rows.keys())
    delta = {
        scene: point_rows[scene]["chamfer_l2"] - random_rows[scene]["chamfer_l2"]
        for scene in common
    }
    selected = []
    for scene in (
        min(delta, key=delta.get),
        max(delta, key=delta.get),
        min(common, key=lambda scene: random_rows[scene]["chamfer_l2"]),
        max(common, key=lambda scene: random_rows[scene]["chamfer_l2"]),
    ):
        if scene not in selected:
            selected.append(scene)
    records = {
        record["sequence_name"]: record
        for record in load_uco3d_protocol(args.uco3d_protocol_dir)["validation_scenes"]
        if record["sequence_name"] in selected
    }
    dataset = TeacherDataset(args.uco3d_root, list(records.values()))
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    random_model = build_model(config, args.random_checkpoint, device)
    point_model = build_model(config, args.pointmae_checkpoint, device)

    overview = plt.figure(figsize=(12, 3.2 * len(selected)))
    overview_axes = overview.subplots(len(selected), 3, squeeze=False)
    manifest = []
    for scene_index, scene in enumerate(selected):
        prepared = prepare_teacher(
            dataset.load(records[scene]),
            int(config["input_points"]),
            int(config["output_queries"]),
            device,
        )
        source, target, _, _ = prepared
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype):
            random_prediction = random_model(source[None])
            point_prediction = point_model(source[None])
        teacher = (
            target[:, :3].float().cpu().numpy(),
            target[:, 7:10].float().cpu().numpy(),
            target[:, 6].float().cpu().numpy(),
        )
        random_arrays = arrays(random_prediction)
        point_arrays = arrays(point_prediction)
        labels = (
            "Teacher target",
            f"Random init | C={random_rows[scene]['chamfer_l2']:.3f} P95={random_rows[scene]['teacher_coverage_p95']:.3f}",
            f"Point-MAE | C={point_rows[scene]['chamfer_l2']:.3f} P95={point_rows[scene]['teacher_coverage_p95']:.3f}",
        )
        payloads = (teacher, random_arrays, point_arrays)
        for column, (payload, label) in enumerate(zip(payloads, labels)):
            scatter_projection(
                overview_axes[scene_index, column], *payload, (0, 1), label
            )
            if column == 0:
                overview_axes[scene_index, column].set_ylabel(scene, fontsize=9)

        figure, axes = plt.subplots(3, 3, figsize=(10.2, 10.0))
        projections = (((0, 1), "XY"), ((0, 2), "XZ"), ((1, 2), "YZ"))
        for row_index, (payload, label) in enumerate(zip(payloads, labels)):
            for column, (dimensions, name) in enumerate(projections):
                scatter_projection(
                    axes[row_index, column], *payload, dimensions,
                    f"{label} | {name}",
                )
        figure.suptitle(
            f"uCO3D {scene}: normalized Teacher latent reconstruction",
            fontsize=12,
        )
        figure.tight_layout()
        filename = f"{scene}_teacher_random_pointmae.png"
        figure.savefig(args.output / filename, dpi=180)
        plt.close(figure)
        manifest.append({
            "scene": scene,
            "file": filename,
            "random": random_rows[scene],
            "pointmae": point_rows[scene],
            "pointmae_chamfer_delta": delta[scene],
        })
    overview.suptitle(
        "Teacher vs decoded latent geometry (XY projection; lower C/P95 is better)",
        fontsize=12,
    )
    overview.tight_layout()
    overview.savefig(args.output / "overview_teacher_random_pointmae.png", dpi=180)
    plt.close(overview)
    (args.output / "visualization_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
