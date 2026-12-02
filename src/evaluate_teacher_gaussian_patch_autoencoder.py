#!/usr/bin/env python3
"""Evaluate and visualize a complete-object Teacher Gaussian autoencoder."""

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

from teacher_gaussian_patch_autoencoder import TeacherGaussianPatchAutoencoder
from train_teacher_gaussian_patch_autoencoder import (
    TeacherObjectDataset,
    prepare_object,
    reconstruction_loss,
)
from train_teacher_visibility_completion import canonical_cameras
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-size", type=int, default=256)
    parser.add_argument("--visual-count", type=int, default=5)
    return parser.parse_args()


def make_model(config, device):
    return TeacherGaussianPatchAutoencoder(
        point_dim=14,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        patch_count=int(config["patch_count"]),
        slots_per_patch=int(config["slots_per_patch"]),
        heads=int(config["heads"]),
        encoder_depth=int(config["encoder_depth"]),
        decoder_depth=int(config["decoder_depth"]),
        extent=float(config["extent"]),
    ).to(device)


@torch.no_grad()
def render_splats(prediction, target, size):
    from gsplat import rasterization

    device = target.device
    viewmats = canonical_cameras(device, 6)
    focal = 0.8 * size
    intrinsics = target.new_tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]]
    )[None].repeat(len(viewmats), 1, 1)

    def run(means, quats, log_scale, opacity, rgb):
        rendered, alpha, _ = rasterization(
            means=means.float(),
            quats=quats.float(),
            scales=torch.exp(log_scale.float()).clamp(1e-5, 2.0),
            opacities=opacity.float().flatten().clamp(1e-5, 1 - 1e-5),
            colors=rgb.float(),
            viewmats=viewmats,
            Ks=intrinsics,
            width=size,
            height=size,
            sh_degree=None,
            near_plane=0.01,
            far_plane=20.0,
        )
        rendered = rendered[..., :3]
        alpha = alpha[..., :1]
        # White composition exposes transparent/sparse failure rather than
        # hiding it against the rasterizer's default black background.
        return (rendered + (1.0 - alpha)).clamp(0, 1), alpha

    target_rgb, target_alpha = run(
        target[:, :3], target[:, 10:14], target[:, 3:6],
        target[:, 6:7], target[:, 7:10],
    )
    predicted_rgb, predicted_alpha = run(
        prediction["xyz"][0], prediction["quaternion"][0],
        prediction["log_scale"][0], prediction["opacity"][0],
        prediction["rgb"][0],
    )
    return target_rgb, target_alpha, predicted_rgb, predicted_alpha


def save_panel(path, scene, rank_label, metrics, images):
    target_rgb, target_alpha, predicted_rgb, predicted_alpha = images
    target_rgb = target_rgb.cpu().numpy()
    predicted_rgb = predicted_rgb.cpu().numpy()
    target_alpha = target_alpha.cpu().numpy()[..., 0]
    predicted_alpha = predicted_alpha.cpu().numpy()[..., 0]
    figure, axes = plt.subplots(6, 4, figsize=(14, 20), constrained_layout=True)
    for view in range(6):
        difference = np.abs(target_rgb[view] - predicted_rgb[view]).mean(axis=-1)
        axes[view, 0].imshow(target_rgb[view]); axes[view, 0].set_title(f"Teacher view {view}")
        axes[view, 1].imshow(predicted_rgb[view]); axes[view, 1].set_title("Autoencoder")
        axes[view, 2].imshow(difference, cmap="magma", vmin=0, vmax=0.35)
        axes[view, 2].set_title(f"RGB |error| mean={difference.mean():.4f}")
        alpha_pair = np.concatenate((target_alpha[view], predicted_alpha[view]), axis=1)
        axes[view, 3].imshow(alpha_pair, cmap="gray", vmin=0, vmax=1)
        axes[view, 3].set_title("Teacher alpha | decoded alpha")
        for axis in axes[view]:
            axis.axis("off")
    figure.suptitle(
        f"{rank_label} scene={scene}  chamfer={metrics['chamfer']:.4f}  "
        f"coverageP95={metrics['coverage_p95']:.4f}  "
        f"rgbL1={metrics['render_rgb']:.4f}  alphaL1={metrics['render_alpha']:.4f}",
        fontsize=13,
    )
    figure.savefig(path, dpi=130)
    plt.close(figure)


def aggregate(rows):
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    selected = json.loads((args.run_dir / "selected_protocol_records.json").read_text())
    selected_names = selected["validation"]
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [by_name[name] for name in selected_names]
    dataset = TeacherObjectDataset(
        args.uco3d_root,
        records,
        args.run_dir / "frozen_protocol_subset_lists.json",
    )
    device = torch.device("cuda:0")
    model = make_model(config, device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = []
    prepared = {}
    predictions = {}
    with torch.no_grad():
        for index, record in enumerate(records):
            scene = record["sequence_name"]
            target = prepare_object(dataset.load(record), int(config["point_count"]))
            if target is None:
                raise RuntimeError(f"selected validation scene became invalid: {scene}")
            target = target[None].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = model(target)
                _, metrics = reconstruction_loss(prediction, target, config, render=True)
            score = (
                metrics["chamfer"] + 1.5 * metrics["coverage_p95"]
                + 0.5 * metrics["precision_p95"]
                + float(config["validation_render_weight"])
                * (metrics["render_rgb"] + metrics["render_alpha"] + metrics["render_dssim"])
            )
            row = {"scene": scene, "score": float(score), **metrics}
            rows.append(row)
            prepared[scene] = target[0].cpu()
            predictions[scene] = {
                key: value.detach().cpu()
                for key, value in prediction.items()
                if isinstance(value, torch.Tensor)
            }
            print(
                f"[eval {index+1}/{len(records)}] scene={scene} "
                f"score={score:.5f} ch={metrics['chamfer']:.4f} "
                f"cov={metrics['coverage_p95']:.4f} rgb={metrics['render_rgb']:.4f}",
                flush=True,
            )
    rows.sort(key=lambda row: row["score"])
    count = min(int(args.visual_count), len(rows))
    if count == 1:
        picks = [0]
    else:
        picks = sorted({round(i * (len(rows) - 1) / (count - 1)) for i in range(count)})
    for rank, row_index in enumerate(picks):
        row = rows[row_index]
        scene = row["scene"]
        label = f"q{row_index/(len(rows)-1):.2f}"
        prediction = {key: value.to(device) for key, value in predictions[scene].items()}
        target = prepared[scene].to(device)
        images = render_splats(prediction, target, int(args.render_size))
        filename = f"{rank+1:02d}_{label}_{scene}_ch{row['chamfer']:.4f}_rgb{row['render_rgb']:.4f}.png"
        save_panel(args.output / filename, scene, label, row, images)
    payload = {
        "checkpoint": str(args.checkpoint),
        "checkpoint_step": int(checkpoint["step"]),
        "validation_scenes": len(rows),
        "aggregate": aggregate(rows),
        "rows_sorted_by_score": rows,
        "visual_quantile_indices": picks,
        "test_split_accessed": False,
    }
    (args.output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[complete] " + json.dumps(payload["aggregate"]), flush=True)


if __name__ == "__main__":
    main()
