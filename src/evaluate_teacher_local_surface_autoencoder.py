#!/usr/bin/env python3
"""Evaluate and visualize the grouped local-surface autoencoder."""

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
from teacher_local_surface_autoencoder import TeacherLocalSurfaceAutoencoder
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from train_teacher_local_surface_autoencoder import (
    build_groups,
    local_reconstruction_loss,
    render_loss,
)
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def aggregate(rows):
    keys = [key for key, value in rows[0].items() if isinstance(value, float)]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = checkpoint["config"]
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [by_name[name] for name in selected["validation"]]
    dataset = TeacherObjectDataset(
        args.uco3d_root, records,
        args.selection_run_dir / "frozen_protocol_subset_lists.json",
    )
    device = torch.device("cuda:0")
    model = TeacherLocalSurfaceAutoencoder(
        point_dim=14, model_dim=int(config["model_dim"]),
        slots_per_group=int(config["slots_per_group"]),
        heads=int(config["heads"]), depth=int(config["depth"]),
        architecture_version=config.get("architecture_version", "v2"),
    ).to(device)
    model.load_state_dict(checkpoint["model"]); model.eval()
    rows = []; scenes = {}
    with torch.no_grad():
        for index, record in enumerate(records):
            scene = record["sequence_name"]
            target = prepare_object(
                dataset.load(record), int(config["groups"]) * int(config["slots_per_group"])
            ).to(device)
            grouped = build_groups(
                target, int(config["groups"]), int(config["slots_per_group"])
            )
            item = {key: value[None].to(device) for key, value in grouped.items()}
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                prediction = model(item["local_features"], item["centers"], item["radii"])
                _, local_metrics = local_reconstruction_loss(
                    prediction, item["target_grouped"], config
                )
            _, image_metrics = render_loss(prediction, target, config)
            row = {"scene": scene, **local_metrics, **image_metrics}
            row["score"] = (
                row["local_ot"] + 0.5 * row["coverage_p95"]
                + (1 - row["silhouette_iou_010"]) + (1 - row["soft_alpha_iou"])
                + float(config.get("selection_scale_weight", 0.0)) * row["scale_l1"]
                + float(config.get("selection_opacity_weight", 0.0)) * row["opacity_l1"]
                + float(config.get("selection_color_weight", 0.0)) * row["color_l1"]
                + float(config.get("selection_quaternion_weight", 0.0)) * row["quaternion_loss"]
                + float(config.get("selection_render_rgb_weight", 0.0)) * row["render_rgb_object"]
            )
            rows.append(row)
            scenes[scene] = (
                target.cpu(),
                {key: value.detach().cpu() for key, value in prediction.items()},
            )
            print(
                f"[eval {index+1}/{len(records)}] {scene} score={row['score']:.4f} "
                f"iou={row['silhouette_iou_010']:.3f} soft={row['soft_alpha_iou']:.3f}",
                flush=True,
            )
    ordered = sorted(rows, key=lambda row: row["score"])
    picks = [0, len(ordered)//2, len(ordered)-1]
    for rank, row_index in enumerate(picks):
        row = ordered[row_index]; scene = row["scene"]
        target, prediction = scenes[scene]
        images = render_splats(
            {key: value.to(device) for key, value in prediction.items()},
            target.to(device), 256,
        )
        metrics = {
            "chamfer": row["local_ot"],
            "coverage_p95": row["coverage_p95"],
            "render_rgb": row["render_rgb_object"],
            "render_alpha": row["render_alpha_support_l1"],
        }
        filename = (
            f"{rank+1:02d}_{['best','median','worst'][rank]}_{scene}_"
            f"iou{row['silhouette_iou_010']:.3f}_soft{row['soft_alpha_iou']:.3f}.png"
        )
        save_panel(args.output / filename, scene, "local-surface-v2", metrics, images)
    payload = {
        "checkpoint": str(args.checkpoint), "checkpoint_step": int(checkpoint["step"]),
        "aggregate": aggregate(rows), "rows_sorted_by_score": ordered,
        "test_split_accessed": False,
    }
    (args.output / "evaluation.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[complete] " + json.dumps(payload["aggregate"]), flush=True)


if __name__ == "__main__":
    main()
