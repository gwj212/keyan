#!/usr/bin/env python3
"""Audit a full-view teacher built from VGGT initialization and 3DGS refinement.

Eight distributed real views initialize VGGT-G within the available GPU
memory.  Their Gaussians are then refined against either 16 views (four held
out for generalization audit) or all 20 real views (teacher fitting ceiling).
No external test scene, generated image, or oracle camera is used at inference;
dataset cameras are used here because this is a training-only teacher audit.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR), "/root/vggt", "/root/genvggt360/vendor"]

from tools import reconstruction as rp
from completion_head import estimate_anisotropic_frame, predicted_foreground_probability
from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from train_anisotropic_real_k import (
    align_dataset_cameras,
    dataset_cameras,
    forward_real_k,
    scale_intrinsics,
)
from co3d_geometry_helpers import (
    angular_distance,
    balanced_validation_records,
    camera_directions,
    farthest_subset,
    load_scene_views,
    object_masks,
    valid_canvas_mask,
)
from train_geodiff_vggt_stage1 import scene_gaussians
from vggt.models.vggt import VGGT
from vggt.models.vggt import unproject_depth_to_world_torch
from vggt.utils.load_fn import load_and_preprocess_images


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path,
        default=Path("/root/genvggt360/legacy/co3d_protocol.json"),
    )
    parser.add_argument(
        "--stage2a", type=Path,
        default=Path("/root/genvggt360/outputs/stage2a_full_v4/best.pt"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=3)
    parser.add_argument(
        "--scene-names", type=str, default="",
        help="Comma-separated validation scene names; overrides --scenes.",
    )
    parser.add_argument("--steps16", type=int, default=200)
    parser.add_argument("--steps20", type=int, default=200)
    parser.add_argument("--render-size", type=int, default=192)
    parser.add_argument(
        "--known-camera-full20-init", action="store_true",
        help="Initialize all 20 real views in the dataset-camera gauge using chunked VGGT depth.",
    )
    parser.add_argument("--max-gaussians", type=int, default=1_200_000)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def load_model(args, device):
    checkpoint = torch.load(args.stage2a, map_location="cpu")
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    rp.load_reconstruction_checkpoint(model, Path("/root/vggt/ckpts/ckpt.pth"))
    model.load_state_dict(checkpoint["vggt_state"], strict=False)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).to(device).eval()
    model._release_depth = True
    del checkpoint
    return model


def choose_initial_views(views, count=8):
    distance = angular_distance(camera_directions(views))
    indices = farthest_subset(distance, count, 0)
    return sorted(indices)


def teacher_sample(views, initial_indices, all_images):
    initial_views = [views[index] for index in initial_indices]
    return {
        "scene": Path(initial_views[0]["image"]).parent.name,
        "input": all_images[initial_indices],
        "condition_gt": all_images[initial_indices],
        "condition_mask": object_masks(initial_views),
        "target_gt": all_images,
        "target_mask": object_masks(views),
        "valid": valid_canvas_mask(initial_views),
        "condition_views": initial_views,
        "target_views": views,
        "orbit_views": views,
        "condition_count": len(initial_indices),
    }


def masked_gaussians(prediction, valid, retained_slots, depth_scale, views):
    """Move VGGT depth/Gaussian attributes into the known dataset-camera gauge."""
    valid_flat = valid.flatten(1).to(prediction["depth"].device)
    retain = torch.zeros_like(valid_flat, dtype=torch.bool)
    retain[retained_slots] = valid_flat[retained_slots]
    extrinsics, intrinsics = dataset_cameras(views)
    extrinsics = extrinsics.to(prediction["depth"].device)
    intrinsics = intrinsics.to(prediction["depth"].device)
    depth = prediction["depth"].float()
    if depth.ndim == 5 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    xyz_grid = unproject_depth_to_world_torch(
        depth / max(float(depth_scale), 1e-6),
        extrinsics[None], intrinsics[None],
    )[0]
    xyz = xyz_grid.flatten(1, 2)[retain]
    attributes = prediction["gaussians"]
    focal = torch.sqrt(intrinsics[:, 0, 0] * intrinsics[:, 1, 1])[:, None]
    footprint = (depth[0] / max(float(depth_scale), 1e-6)).flatten(1) / focal
    footprint = (0.75 * footprint[retain]).clamp_min(1e-6)
    # Use the projected pixel footprint in the known-camera gauge.  Importing
    # the Gaussian head's anisotropic frame would also import its residual
    # predicted-camera rotation, which is exactly what this audit removes.
    isotropic_scale = footprint[:, None].expand(-1, 3)
    rotation = torch.zeros((len(xyz), 4), device=xyz.device, dtype=torch.float32)
    rotation[:, 0] = 1.0
    return {
        "xyz": xyz.float(),
        "rotation": rotation,
        "scale": isotropic_scale,
        # Twenty source layers otherwise saturate alpha before optimization.
        "opacity": (0.25 * attributes["opacity"][0][retain].float()).clamp_min(1e-4),
        "color": attributes["color"][0][retain].float(),
    }


def known_camera_full20_initial(model, views, all_images, device, dtype, max_gaussians):
    """Cover every real view using three overlapping eight-view VGGT passes."""
    chunks = (
        (list(range(0, 8)), list(range(0, 8))),
        (list(range(6, 14)), list(range(2, 8))),
        (list(range(12, 20)), list(range(2, 8))),
    )
    parts, chunk_audits = [], []
    for global_indices, retained_slots in chunks:
        chunk_views = [views[index] for index in global_indices]
        sample = teacher_sample(views, global_indices, all_images)
        prediction, _ = forward_real_k(model, sample["input"], device, dtype)
        foreground = predicted_foreground_probability(prediction, sample["valid"], 8)
        frame = estimate_anisotropic_frame(prediction, foreground, sample["valid"], 8)
        _, _, alignment = align_dataset_cameras(prediction, sample, frame, device)
        part = masked_gaussians(
            prediction, sample["valid"], retained_slots,
            alignment["similarity_scale"], chunk_views,
        )
        parts.append(part)
        chunk_audits.append({
            "global_indices": global_indices,
            "retained_global_indices": [global_indices[index] for index in retained_slots],
            **alignment,
            "retained_gaussians": int(part["xyz"].shape[0]),
        })
        del prediction, foreground, frame
        torch.cuda.empty_cache()
    initial = {key: torch.cat([part[key] for part in parts], dim=0) for key in parts[0]}
    count = int(initial["xyz"].shape[0])
    if max_gaussians and count > max_gaussians:
        # Deterministic uniform subsampling retains contributions from the full
        # concatenated 20-view orbit while bounding optimizer/rasterizer memory.
        indices = torch.linspace(
            0, count - 1, steps=max_gaussians, device=initial["xyz"].device
        ).round().long()
        initial = {key: value[indices] for key, value in initial.items()}
    extrinsics, intrinsics = dataset_cameras(views)
    return (
        {key: value.detach().float() for key, value in initial.items()},
        extrinsics.to(device), intrinsics.to(device), chunk_audits,
    )


class ExplicitGaussians(torch.nn.Module):
    def __init__(self, initial):
        super().__init__()
        self.xyz = torch.nn.Parameter(initial["xyz"].detach().float().clone())
        self.rotation = torch.nn.Parameter(initial["rotation"].detach().float().clone())
        self.log_scale = torch.nn.Parameter(initial["scale"].detach().float().clamp_min(1e-6).log())
        opacity = initial["opacity"].detach().float().clamp(1e-4, 1 - 1e-4)
        color = initial["color"].detach().float().clamp(1e-4, 1 - 1e-4)
        self.opacity_logit = torch.nn.Parameter(torch.logit(opacity))
        self.color_logit = torch.nn.Parameter(torch.logit(color))
        self.register_buffer("xyz_initial", self.xyz.detach().clone())
        self.register_buffer("log_scale_initial", self.log_scale.detach().clone())

    def values(self):
        identity = self.rotation.new_tensor((1.0, 0.0, 0.0, 0.0))
        rotation = F.normalize(self.rotation + 1e-6 * identity, dim=-1)
        return {
            "xyz": self.xyz,
            "rotation": rotation,
            "scale": self.log_scale.clamp(-12, 3).exp(),
            "opacity": torch.sigmoid(self.opacity_logit),
            "color": torch.sigmoid(self.color_logit),
        }


def optimizer_for(teacher):
    return torch.optim.Adam([
        {"params": [teacher.xyz], "lr": 3e-4},
        {"params": [teacher.rotation], "lr": 5e-4},
        {"params": [teacher.log_scale], "lr": 2e-3},
        {"params": [teacher.opacity_logit], "lr": 1e-2},
        {"params": [teacher.color_logit], "lr": 1e-2},
    ])


def resize_targets(images, masks, valid, size, device):
    rgb = F.interpolate(
        images.float().to(device), (size, size), mode="bilinear",
        align_corners=False, antialias=True,
    )
    obj = F.interpolate(masks[:, None].float().to(device), (size, size), mode="nearest")[:, 0]
    canvas = F.interpolate(valid[:, None].float().to(device), (size, size), mode="nearest")[:, 0]
    return rgb, obj, canvas


def region_metrics(rgb, alpha, target, object_mask, canvas_mask):
    general = view_metrics(rgb, alpha, target, object_mask)
    dilated = F.max_pool2d(object_mask[None, None], 9, stride=1, padding=4)[0, 0]
    background = canvas_mask * (1.0 - dilated)
    pixels = background.sum().clamp_min(1.0)
    error = rgb - target
    mse = (error.square().mean(0) * background).sum() / pixels
    l1 = (error.abs().mean(0) * background).sum() / pixels
    return {
        key: float(value) for key, value in general.items()
        if key not in ("loss", "object_loss")
    } | {
        "background_psnr": float(-10 * torch.log10(mse.clamp_min(1e-10))),
        "background_l1": float(l1),
        "background_alpha": float((alpha * background).sum() / pixels),
        "background_black_rate": float(((rgb.mean(0) < 0.02).float() * background).sum() / pixels),
    }


def aggregate(rows):
    if not rows:
        return {}
    return {
        key: float(np.mean([row[key] for row in rows]))
        for key in rows[0]
    }


def evaluate(gaussians, extrinsics, intrinsics, targets, masks, valid, indices, size):
    rgb_targets, object_masks_, canvas_masks = resize_targets(targets, masks, valid, size, extrinsics.device)
    scaled_intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    rows, renders = [], []
    with torch.no_grad():
        for index in indices:
            rgb, alpha = rasterize(
                gaussians, extrinsics[index], scaled_intrinsics[index], bottom, size
            )
            rows.append(region_metrics(
                rgb, alpha, rgb_targets[index], object_masks_[index], canvas_masks[index]
            ))
            renders.append((index, rgb.detach().cpu()))
    return aggregate(rows), renders


def refine(initial, extrinsics, intrinsics, targets, masks, valid, train_indices, steps, size):
    teacher = ExplicitGaussians(initial).to(extrinsics.device)
    optimizer = optimizer_for(teacher)
    rgb_targets, object_masks_, canvas_masks = resize_targets(
        targets, masks, valid, size, extrinsics.device
    )
    scaled_intrinsics = scale_intrinsics(intrinsics, size)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    trace = []
    rng = random.Random(20261103 + len(train_indices))
    for step in range(steps):
        index = train_indices[rng.randrange(len(train_indices))]
        values = teacher.values()
        rgb, alpha = rasterize(
            values, extrinsics[index], scaled_intrinsics[index], bottom, size
        )
        metrics = view_metrics(rgb, alpha, rgb_targets[index], object_masks_[index])
        # Keep the refined field close to VGGT initialization while allowing
        # photometric correction. Canvas coverage prevents opacity collapse.
        radius = torch.linalg.vector_norm(teacher.xyz_initial.std(dim=0)).clamp_min(1e-3)
        xyz_regularizer = (teacher.xyz - teacher.xyz_initial).abs().mean() / radius
        scale_regularizer = (teacher.log_scale - teacher.log_scale_initial).abs().mean()
        coverage = (alpha * canvas_masks[index]).sum() / canvas_masks[index].sum().clamp_min(1.0)
        loss = metrics["loss"] + 0.01 * xyz_regularizer + 0.001 * scale_regularizer + 0.02 * F.relu(0.7 - coverage)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite teacher loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad = float(torch.nn.utils.clip_grad_norm_(teacher.parameters(), 5.0))
        optimizer.step()
        if step % 10 == 0 or step + 1 == steps:
            trace.append({
                "step": step + 1, "view": int(index), "loss": float(loss),
                "psnr": metrics["psnr"], "ssim": metrics["ssim"],
                "coverage": float(coverage), "grad_norm": grad,
            })
    return teacher.values(), trace


def save_montage(path, target_images, before, after, size):
    pairs = []
    after_by_index = dict(after)
    for index, rgb in before[:4]:
        if index not in after_by_index:
            continue
        target = F.interpolate(target_images[index : index + 1].float(), (size, size), mode="bilinear", align_corners=False, antialias=True)[0]
        pairs.append((index, target, rgb, after_by_index[index]))
    if not pairs:
        return
    label = 34
    canvas = Image.new("RGB", (size * 3, len(pairs) * (size + label)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, (index, target, initial, refined) in enumerate(pairs):
        y = row * (size + label)
        draw.text((8, y + 8), f"view {index}: GT", fill="black")
        draw.text((size + 8, y + 8), "VGGT init", fill="black")
        draw.text((2 * size + 8, y + 8), "refined teacher", fill="black")
        for column, tensor in enumerate((target, initial, refined)):
            array = (tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            canvas.paste(Image.fromarray(array), (column * size, y + label))
    canvas.save(path)


def main():
    args = parse_args()
    if args.smoke_only:
        args.scenes, args.steps16, args.steps20 = 1, 2, 2
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")
    if args.scene_names:
        requested = [name.strip() for name in args.scene_names.split(",") if name.strip()]
        by_name = {
            record["scene"]: record
            for record in protocol["train_scenes"] + protocol["validation_scenes"]
        }
        missing = [name for name in requested if name not in by_name]
        if missing:
            raise KeyError(f"validation scenes not found: {missing}")
        records = [by_name[name] for name in requested]
    else:
        records = balanced_validation_records(protocol["validation_scenes"], args.scenes)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model = load_model(args, device)
    all_results = []
    started = time.perf_counter()
    for scene_index, record in enumerate(records):
        views = load_scene_views(record, protocol)
        if len(views) != 20:
            raise RuntimeError(f"{record['scene']} has {len(views)} selected views")
        all_images = load_and_preprocess_images([view["image"] for view in views], mode="pad")
        masks = object_masks(views)
        valid = valid_canvas_mask(views)
        initial_indices = choose_initial_views(views, 8)
        if args.known_camera_full20_init:
            initial, extrinsics, intrinsics, alignment = known_camera_full20_initial(
                model, views, all_images, device, dtype, args.max_gaussians
            )
            prediction = None
        else:
            sample = teacher_sample(views, initial_indices, all_images)
            prediction, _ = forward_real_k(model, sample["input"], device, dtype)
            foreground = predicted_foreground_probability(prediction, sample["valid"], 8)
            frame = estimate_anisotropic_frame(prediction, foreground, sample["valid"], 8)
            extrinsics, intrinsics, alignment = align_dataset_cameras(
                prediction, sample, frame, device
            )
            initial = scene_gaussians(prediction, sample["valid"])
            initial = {key: value.detach().float() for key, value in initial.items()}
        # Four regularly spaced views are never used by the 16-view teacher.
        heldout = [2, 7, 12, 17]
        train16 = [index for index in range(20) if index not in heldout]
        direct_train, _ = evaluate(initial, extrinsics, intrinsics, all_images, masks, valid, train16, args.render_size)
        direct_holdout, before_holdout = evaluate(initial, extrinsics, intrinsics, all_images, masks, valid, heldout, args.render_size)
        teacher16, trace16 = refine(
            initial, extrinsics, intrinsics, all_images, masks, valid,
            train16, args.steps16, args.render_size,
        )
        refined16_train, _ = evaluate(teacher16, extrinsics, intrinsics, all_images, masks, valid, train16, args.render_size)
        refined16_holdout, after_holdout = evaluate(teacher16, extrinsics, intrinsics, all_images, masks, valid, heldout, args.render_size)
        teacher20, trace20 = refine(
            initial, extrinsics, intrinsics, all_images, masks, valid,
            list(range(20)), args.steps20, args.render_size,
        )
        refined20_all, _ = evaluate(teacher20, extrinsics, intrinsics, all_images, masks, valid, list(range(20)), args.render_size)
        scene_dir = args.output / record["scene"]
        scene_dir.mkdir(parents=True, exist_ok=True)
        save_montage(scene_dir / "heldout_before_after.png", all_images, before_holdout, after_holdout, args.render_size)
        torch.save({"gaussians": {key: value.cpu() for key, value in teacher20.items()}, "views": list(range(20))}, scene_dir / "teacher20.pt")
        result = {
            "scene": record["scene"], "category": record["category"],
            "initial_indices": list(range(20)) if args.known_camera_full20_init else initial_indices,
            "known_camera_full20_init": args.known_camera_full20_init,
            "heldout_indices": heldout,
            "gaussian_count": int(initial["xyz"].shape[0]), "alignment": alignment,
            "direct16_train": direct_train, "direct16_holdout": direct_holdout,
            "refined16_train": refined16_train, "refined16_holdout": refined16_holdout,
            "refined20_all": refined20_all, "trace16": trace16, "trace20": trace20,
        }
        (scene_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        all_results.append(result)
        (args.output / "progress.json").write_text(json.dumps(all_results, indent=2) + "\n")
        print(f"TEACHER {scene_index + 1}/{len(records)} {record['scene']} "
              f"holdout_psnr={direct_holdout['psnr']:.3f}->{refined16_holdout['psnr']:.3f}", flush=True)
        del prediction, initial, teacher16, teacher20
        torch.cuda.empty_cache()
    keys = ("direct16_train", "direct16_holdout", "refined16_train", "refined16_holdout", "refined20_all")
    summary = {
        key: aggregate([result[key] for result in all_results]) for key in keys
    }
    report = {
        "scenes": len(all_results), "render_size": args.render_size,
        "initial_views": 20 if args.known_camera_full20_init else 8,
        "known_camera_full20_init": args.known_camera_full20_init,
        "teacher16_steps": args.steps16,
        "teacher20_steps": args.steps20, "summary": summary,
        "elapsed_seconds": time.perf_counter() - started,
        "test_split_accessed": False, "generated_images_used": False,
        "teacher_method": (
            "chunked all-20-view VGGT depth initialization in the known dataset-camera gauge "
            "plus explicit 3DGS parameter refinement using 16/all 20 real views"
            if args.known_camera_full20_init else
            "8 distributed real-view VGGT-G initialization plus explicit 3DGS parameter refinement using 16/all 20 real views"
        ),
        "results": all_results,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
