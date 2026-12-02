#!/usr/bin/env python3
"""Render visible-only, complete Teacher and predicted completion side by side."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch

from evaluate_teacher_visibility_completion import make_model
from train_teacher_visibility_completion import (
    FullSceneTeacherDataset,
    canonical_cameras,
    prepare_case,
)
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="best_composite.pt")
    return parser.parse_args()


def rasterize_features(features, viewmats, intrinsics, size):
    from gsplat import rasterization

    rgb, alpha, _ = rasterization(
        means=features[:, :3].float(),
        quats=features[:, 10:14].float(),
        scales=torch.exp(features[:, 3:6].float()).clamp(1e-5, 3.0),
        opacities=features[:, 6].float().clamp(1e-5, 1.0 - 1e-5),
        colors=features[:, 7:10].float().clamp(0, 1),
        viewmats=viewmats,
        Ks=intrinsics,
        width=size,
        height=size,
        sh_degree=None,
        near_plane=0.01,
        far_plane=30.0,
    )
    return (rgb[..., :3] + (1.0 - alpha)).clamp(0, 1)


def render_case(model, sample, config, device, size=256):
    source = sample["source"].to(device)
    target = sample["target"].to(device)
    target_branch = sample["target_branch"].to(device)
    context = sample["context"][None].to(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        prediction = model.decode(model.encode_prior(source[None], context))
    object_mask = prediction["branch_id"][0] == 0
    object_indices = torch.nonzero(object_mask, as_tuple=False)[:, 0]
    presence = torch.sigmoid(prediction["presence_logit"][0, object_mask].float())
    count = int(
        prediction["predicted_log_count"][0, 0]
        .float().exp().sub(1).detach().clamp(32, len(object_indices)).item()
    )
    top = torch.topk(presence, count).indices
    selected = object_indices[top]
    predicted = torch.cat(
        (
            prediction["xyz"][0, selected].float(),
            prediction["log_scale"][0, selected].float(),
            (prediction["opacity"][0, selected].float() * presence[top, None]),
            prediction["rgb"][0, selected].float(),
            prediction["quaternion"][0, selected].float(),
        ),
        dim=1,
    )
    source_object = source[source[:, 14] > 0.5, :14].float()
    target_object = target[target_branch == 0, :14].float()
    rendered_prediction = (
        torch.cat((source_object, predicted), dim=0)
        if bool(config.get("residual_object_completion", False))
        else predicted
    )
    viewmats = canonical_cameras(device, 2)
    focal = 0.80 * size
    intrinsics = torch.tensor(
        [[focal, 0, size / 2], [0, focal, size / 2], [0, 0, 1]],
        device=device,
        dtype=torch.float32,
    )[None].repeat(2, 1, 1)
    with torch.no_grad():
        visible = rasterize_features(source_object, viewmats, intrinsics, size)
        teacher = rasterize_features(target_object, viewmats, intrinsics, size)
        completed = rasterize_features(rendered_prediction, viewmats, intrinsics, size)
    return visible, teacher, completed, count


def tensor_image(value):
    array = (value.detach().cpu().numpy() * 255).round().astype(np.uint8)
    return Image.fromarray(array)


def make_panel(visible, teacher, completed, title, output):
    size = visible.shape[1]
    header = 28
    canvas = Image.new("RGB", (size * 4, header + size * 2), "white")
    draw = ImageDraw.Draw(canvas)
    labels = ("Visible input", "Complete Teacher", "Predicted complete", "Absolute error x3")
    for column, label in enumerate(labels):
        draw.text((column * size + 6, 7), label, fill="black")
    for row in range(2):
        error = (completed[row] - teacher[row]).abs().mul(3.0).clamp(0, 1)
        images = (visible[row], teacher[row], completed[row], error)
        for column, image in enumerate(images):
            canvas.paste(tensor_image(image), (column * size, header + row * size))
    draw.text((6, header + 4), title, fill="black")
    canvas.save(output)


def main():
    args = parse_args()
    config = json.loads((args.run / "config.json").read_text())
    comparison = json.loads((args.run / "checkpoint_comparison.json").read_text())
    rows = comparison["checkpoints"][args.checkpoint]["rows"]
    selected = []
    for k in (1, 2, 4, 8):
        candidates = sorted(
            [row for row in rows if row["k"] == k],
            key=lambda row: row["object_missing_coverage_p95"],
        )
        for index, tier in ((len(candidates) // 2, "median"), (-1, "hard")):
            row = candidates[index]
            selected.append((row, tier))
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    train_records = protocol["train_scenes"][: int(config["train_scenes"])]
    validation_records = protocol["validation_scenes"][: int(config["validation_scenes"])]
    records = {record["sequence_name"]: record for record in validation_records}
    dataset = FullSceneTeacherDataset(
        args.uco3d_root,
        train_records + validation_records,
        args.run / "frozen_protocol_subset_lists.json",
    )
    device = torch.device("cuda:0")
    model = make_model(config, device)
    checkpoint = torch.load(args.run / args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    destination = args.run / "qualitative_object_completion"
    destination.mkdir(exist_ok=True)
    manifest = []
    for row, tier in selected:
        sample = prepare_case(
            dataset, records[row["scene"]], row["k"], row["policy"], config, device
        )
        visible, teacher, completed, count = render_case(model, sample, config, device)
        filename = (
            f"K{row['k']}_{tier}_{row['scene']}_{row['policy']}_"
            f"miss{row['object_missing_coverage_p95']:.3f}.png"
        )
        title = (
            f"{row['scene']} K={row['k']} {row['policy']} {tier}; "
            f"predicted object Gaussians={count}"
        )
        make_panel(visible, teacher, completed, title, destination / filename)
        manifest.append({"file": filename, "tier": tier, "row": row, "predicted_count": count})
        print(f"[visual] {filename}", flush=True)
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[complete] {destination}", flush=True)


if __name__ == "__main__":
    main()
