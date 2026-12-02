#!/usr/bin/env python3
"""Export stratified real-render panels for the VGGT/N1 joint bridge."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT), str(PROJECT / "src"),
    str(PROJECT / "vendor" / "uco3d"), str(PROJECT / "vendor"),
    "/root/vggt", "/root/genvggt360/vendor",
]

from adapointr_vggt_gaussian_bridge import world_completion
from completion_head import append_completion
from gaussian_render_helpers import rasterize
from train_adapointr_vggt_gaussian_bridge import (
    bridge_loss, load_adapointr, load_vggt, make_case, proportional_hw,
)
from train_anisotropic_real_k import scale_intrinsics
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol
from vggt_conditioned_surface_token_flow import VGGTConditionedSurfaceGaussianBridge


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--adapointr-checkpoint", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def to_image(tensor, hw):
    value = F.interpolate(
        tensor[None].float(), hw, mode="bilinear",
        align_corners=False, antialias=True,
    )[0]
    value = (
        value.permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255
    ).round().astype(np.uint8)
    return Image.fromarray(value)


def make_panel(items, captions, footer):
    width, height = items[0].size
    top, bottom = 30, 34
    canvas = Image.new("RGB", (width * len(items), height + top + bottom), "white")
    draw = ImageDraw.Draw(canvas)
    for index, (item, caption) in enumerate(zip(items, captions)):
        canvas.paste(item, (index * width, top))
        draw.text((index * width + 5, 8), caption, fill="black")
    draw.text((5, top + height + 8), footer, fill="black")
    return canvas


def main():
    args = parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((args.run / "config.json").read_text())
    paired = json.loads((args.run / "paired_validation.json").read_text())
    render_rows = paired["render_rows"]
    local_lookup = {
        (row["scene"], int(row["K"])): row for row in paired["local_rows"]
    }
    selected = []
    selected_keys = set()
    for k in (1, 2, 4):
        rows = [row for row in render_rows if int(row["K"]) == k]
        rows.sort(key=lambda row: row["candidate_object_psnr"] - row["base_object_psnr"])
        for label, index in (("worst", 0), ("median", len(rows)//2), ("best", -1)):
            row = rows[index]
            selected.append((label, row)); selected_keys.add((row["scene"], k, row["view"]))
    # Explicit topology stress case retained from the Teacher-only audit.
    for k in (1, 2):
        rows = [
            row for row in render_rows
            if row["scene"] == "1-56299-42327" and int(row["K"]) == k
        ]
        if rows:
            row = rows[0]
            key = (row["scene"], k, row["view"])
            if key not in selected_keys:
                selected.append(("topology", row)); selected_keys.add(key)

    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    val_by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    frozen = json.loads(
        (args.selection_run_dir / "selected_protocol_records.json").read_text()
    )
    records = [val_by_name[name] for name in frozen["validation"]]
    by_name = {row["sequence_name"]: (index, row) for index, row in enumerate(records)}
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, records, load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop", long_side=518,
        patch_size=14, minimum_short_side=168,
    )
    device, dtype = torch.device("cuda:0"), torch.bfloat16
    vggt = load_vggt(args.stage2a, device)
    prior = load_adapointr(args.pointr_root, args.adapointr_checkpoint, device)
    model = VGGTConditionedSurfaceGaussianBridge(
        geometry_dim=int(config["geometry_dim"]),
        model_dim=int(config["model_dim"]), heads=int(config["heads"]),
        depth=int(config["depth"]),
        slots_per_candidate=int(config["slots_per_candidate"]),
        maximum_offset=float(config["maximum_offset"]),
        context_count=int(config["visible_context_count"]),
        context_slots=int(config["visible_context_slots"]),
        flow_steps=int(config["validation_flow_steps"]),
        flow_noise_scale=float(config["flow_noise_scale"]),
    ).to(device).eval()
    checkpoint = torch.load(
        (args.run / "render/best.pt" if (args.run / "render/best.pt").is_file() else args.run / "best_render.pt"),
        map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["model"])

    manifest = []
    for rank, (label, row) in enumerate(selected, 1):
        scene, k, view = row["scene"], int(row["K"]), int(row["view"])
        scene_index, record = by_name[scene]
        step = int(config["validation_step_base"]) + scene_index * 4 + k
        policy = "distributed" if (scene_index + k) % 2 == 0 else "clustered"
        case, runtime = make_case(
            prior, vggt, adapter, record, step, k, policy,
            config, device, dtype,
        )
        with torch.no_grad():
            _, _, prediction = bridge_loss(model, case, config, device)
            completion = world_completion(
                prediction, runtime["frame"].centre, runtime["frame"].radius
            )
            candidate = append_completion(runtime["base"], completion)
            source_hw = tuple(runtime["sample"]["input"].shape[-2:])
            hw = proportional_hw(source_hw, 384)
            intrinsics = scale_intrinsics(
                runtime["target_intrinsics"], hw, source_hw=source_hw
            )
            bottom = runtime["target_extrinsics"].new_tensor([[0., 0., 0., 1.]])
            base_rgb, _ = rasterize(
                runtime["base"], runtime["target_extrinsics"][view],
                intrinsics[view], bottom, hw,
            )
            final_rgb, _ = rasterize(
                candidate, runtime["target_extrinsics"][view],
                intrinsics[view], bottom, hw,
            )
            completion_rgb, completion_alpha = rasterize(
                completion, runtime["target_extrinsics"][view],
                intrinsics[view], bottom, hw,
            )
            target = F.interpolate(
                runtime["sample"]["target_gt"][view:view+1].to(device), hw,
                mode="bilinear", align_corners=False, antialias=True,
            )[0]
            target_error = (final_rgb - target).abs().mean(0)
            introduced = (final_rgb - base_rgb).abs().mean(0)
            target_heat = torch.stack((target_error, 0.25 * target_error, torch.zeros_like(target_error))).clamp(0, 1)
            change_heat = torch.stack((introduced, torch.zeros_like(introduced), 0.8 * introduced)).clamp(0, 1)
            completion_visual = completion_rgb * completion_alpha[None] + 0.12 * (1 - completion_alpha[None])
            values = [
                to_image(runtime["sample"]["input"][0].to(device), hw),
                to_image(target, hw), to_image(base_rgb, hw),
                to_image(completion_visual, hw), to_image(final_rgb, hw),
                to_image(change_heat, hw), to_image(target_heat, hw),
            ]
        delta_full = row["candidate_psnr"] - row["base_psnr"]
        delta_object = row["candidate_object_psnr"] - row["base_object_psnr"]
        local = local_lookup[(scene, k)]
        footer = (
            f"{label} scene={scene} K={k} view={view} | full PSNR "
            f"{row['base_psnr']:.3f}->{row['candidate_psnr']:.3f} ({delta_full:+.3f}) | "
            f"object {row['base_object_psnr']:.3f}->{row['candidate_object_psnr']:.3f} "
            f"({delta_object:+.3f}) | completion={local['accepted_gaussians']} Gaussians"
        )
        output = args.output / (
            f"{rank:02d}_{label}_K{k}_{scene}_view{view}_dobj{delta_object:+.3f}.png"
        )
        make_panel(
            values,
            ["Input[0]", "Target GT", "VGGT reconstruction", "Completion only",
             "Reconstruction + completion", "Introduced change", "Absolute target error"],
            footer,
        ).save(output)
        manifest.append({
            "file": output.name, "scene": scene, "K": k, "view": view,
            "tier": label, "full_psnr_delta": delta_full,
            "object_psnr_delta": delta_object,
            "accepted_gaussians": local["accepted_gaussians"],
        })
        print(f"[visual {rank}/{len(selected)}] {output.name}", flush=True)
        torch.cuda.empty_cache()
    (args.output / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
