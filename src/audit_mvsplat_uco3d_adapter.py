#!/usr/bin/env python3
"""Internal-only camera and valid-canvas audit for the MVSplat uCO3D adapter.

This script deliberately performs no learned inference and never reads the
sealed test manifest.  It verifies the deterministic conversion from uCO3D's
OpenCV world-to-camera matrices and pixel intrinsics to MVSplat's OpenCV
camera-to-world matrices and normalized intrinsics.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--mvsplat-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source-size", type=int, default=518)
    parser.add_argument("--native-size", type=int, default=256)
    return parser.parse_args()


def w2c4(view: dict) -> torch.Tensor:
    matrix = torch.eye(4, dtype=torch.float64)
    matrix[:3] = torch.as_tensor(view["extrinsic"], dtype=torch.float64)
    return matrix


def normalized_intrinsics(view: dict) -> torch.Tensor:
    matrix = torch.as_tensor(view["intrinsic"], dtype=torch.float64).clone()
    matrix[0] /= float(view["width"])
    matrix[1] /= float(view["height"])
    return matrix


def project_direct(
    points_world: torch.Tensor, world_to_camera: torch.Tensor, intrinsic: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    points_h = torch.cat(
        (points_world, torch.ones_like(points_world[..., :1])), dim=-1
    )
    camera = torch.einsum("ij,nj->ni", world_to_camera, points_h)[..., :3]
    projected = torch.einsum("ij,nj->ni", intrinsic, camera)
    uv = projected[..., :2] / projected[..., 2:].clamp_min(1e-12)
    return uv, camera[..., 2] > 0


def synthetic_world_points(
    camera_to_world: torch.Tensor, intrinsic: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    uv = torch.tensor(
        [
            [0.10, 0.10],
            [0.50, 0.10],
            [0.90, 0.10],
            [0.10, 0.50],
            [0.50, 0.50],
            [0.90, 0.50],
            [0.10, 0.90],
            [0.50, 0.90],
            [0.90, 0.90],
        ],
        dtype=torch.float64,
    )
    uv = uv.repeat_interleave(3, dim=0)
    depth = torch.tensor([1.0, 3.0, 10.0], dtype=torch.float64).repeat(9)
    uv_h = torch.cat((uv, torch.ones_like(uv[..., :1])), dim=-1)
    rays = torch.einsum("ij,nj->ni", torch.linalg.inv(intrinsic), uv_h)
    camera = rays * depth[:, None]
    camera_h = torch.cat((camera, torch.ones_like(camera[..., :1])), dim=-1)
    world = torch.einsum("ij,nj->ni", camera_to_world, camera_h)[..., :3]
    return world, uv


def bbox(mask: torch.Tensor) -> list[int] | None:
    ys, xs = torch.where(mask)
    if len(xs) == 0:
        return None
    return [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]


def mask_iou(left: torch.Tensor, right: torch.Tensor) -> float:
    intersection = torch.logical_and(left, right).sum().item()
    union = torch.logical_or(left, right).sum().item()
    return float(intersection / max(union, 1))


def tensor_to_image(image: torch.Tensor) -> Image.Image:
    array = (
        image.detach().cpu().permute(1, 2, 0).clamp(0, 1).numpy() * 255.0
    ).round().astype(np.uint8)
    return Image.fromarray(array, mode="RGB")


def save_canvas_panel(path: Path, image: torch.Tensor, valid: torch.Tensor) -> dict:
    original = tensor_to_image(image)
    valid_image = Image.fromarray((valid.cpu().numpy() * 255).astype(np.uint8), mode="L")
    native = original.resize((256, 256), Image.Resampling.BILINEAR)
    native_valid = valid_image.resize((256, 256), Image.Resampling.NEAREST)
    roundtrip = native.resize(original.size, Image.Resampling.BILINEAR)
    roundtrip_valid = native_valid.resize(original.size, Image.Resampling.NEAREST)

    overlay = original.copy()
    invalid = np.asarray(valid_image) == 0
    overlay_array = np.asarray(overlay).copy()
    overlay_array[invalid] = np.array([220, 30, 30], dtype=np.uint8)
    overlay = Image.fromarray(overlay_array, mode="RGB")

    display_native = native.resize(original.size, Image.Resampling.NEAREST)
    display_roundtrip = np.asarray(roundtrip).copy()
    display_roundtrip[np.asarray(roundtrip_valid) == 0] = 0
    display_roundtrip = Image.fromarray(display_roundtrip, mode="RGB")
    labels = ["uCO3D 518", "valid overlay", "MVSplat 256", "roundtrip valid"]
    columns = [original, overlay, display_native, display_roundtrip]
    header = 32
    panel = Image.new("RGB", (original.width * len(columns), original.height + header))
    draw = ImageDraw.Draw(panel)
    for index, (label, column) in enumerate(zip(labels, columns)):
        x = index * original.width
        panel.paste(column, (x, header))
        draw.text((x + 8, 8), label, fill="white")
    path.parent.mkdir(parents=True, exist_ok=True)
    panel.save(path)

    native_mask_tensor = torch.from_numpy(np.asarray(native_valid) >= 128)
    roundtrip_mask_tensor = torch.from_numpy(np.asarray(roundtrip_valid) >= 128)
    return {
        "valid_fraction": float(valid.float().mean()),
        "source_bbox": bbox(valid),
        "native_bbox": bbox(native_mask_tensor),
        "roundtrip_bbox": bbox(roundtrip_mask_tensor),
        "roundtrip_iou": mask_iou(valid, roundtrip_mask_tensor),
        "panel": path.name,
    }


def audit_sample(split: str, sample: dict, output: Path) -> dict:
    # Import only after the caller has prepended the official MVSplat checkout
    # to PYTHONPATH.  This makes the test exercise the authors' projection code.
    from src.geometry.projection import project as mvsplat_project

    views = sample["condition_views"] + sample["target_views"]
    per_view = []
    for view in views:
        world_to_camera = w2c4(view)
        camera_to_world = torch.linalg.inv(world_to_camera)
        intrinsic = normalized_intrinsics(view)
        world, expected_uv = synthetic_world_points(camera_to_world, intrinsic)
        direct_uv, direct_front = project_direct(world, world_to_camera, intrinsic)
        model_uv, model_front = mvsplat_project(world, camera_to_world, intrinsic)
        per_view.append(
            {
                "frame_number": int(view["frame_number"]),
                "rotation_determinant": float(torch.linalg.det(camera_to_world[:3, :3])),
                "c2w_w2c_identity_max_abs": float(
                    (camera_to_world @ world_to_camera - torch.eye(4, dtype=torch.float64))
                    .abs()
                    .max()
                ),
                "direct_roundtrip_max_normalized": float(
                    (direct_uv - expected_uv).abs().max()
                ),
                "mvsplat_roundtrip_max_normalized": float(
                    (model_uv - expected_uv).abs().max()
                ),
                "mvsplat_direct_max_normalized": float(
                    (model_uv - direct_uv).abs().max()
                ),
                "all_points_in_front": bool(direct_front.all() and model_front.all()),
                "normalized_intrinsics": intrinsic.tolist(),
                "camera_center": camera_to_world[:3, 3].tolist(),
            }
        )

    condition_c2w = [torch.linalg.inv(w2c4(view)) for view in sample["condition_views"]]
    baseline = float(
        torch.linalg.norm(condition_c2w[0][:3, 3] - condition_c2w[1][:3, 3])
    )
    canvas = []
    for index, (image, valid) in enumerate(zip(sample["input"], sample["valid"])):
        canvas.append(
            save_canvas_panel(
                output / f"{split}_condition{index}_canvas.png", image, valid
            )
        )
    return {
        "scene": sample["scene"],
        "condition_frames": [int(view["frame_number"]) for view in sample["condition_views"]],
        "target_frames": [int(view["frame_number"]) for view in sample["target_views"]],
        "condition_baseline_dataset_units": baseline,
        "mvsplat_fixed_near": 1.0,
        "mvsplat_fixed_far": 100.0,
        "camera_tests": per_view,
        "canvas_tests": canvas,
    }


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = load_uco3d_protocol(args.protocol_dir)
    results = {}
    for split in ("train", "validation"):
        records = protocol[f"{split}_scenes"]
        record = records[0]
        adapter = UCO3DRealKAdapter(
            args.uco3d_root, [record], image_size=args.source_size
        )
        sample = adapter.load_sample(
            record,
            step=0,
            condition_count=2,
            target_count=1,
            policy="clustered",
        )
        results[split] = audit_sample(split, sample, args.output)

    all_camera_tests = [
        test
        for result in results.values()
        for test in result["camera_tests"]
    ]
    all_canvas_tests = [
        test
        for result in results.values()
        for test in result["canvas_tests"]
    ]
    max_projection_error = max(
        test["mvsplat_direct_max_normalized"] for test in all_camera_tests
    )
    min_canvas_iou = min(test["roundtrip_iou"] for test in all_canvas_tests)
    # MVSplat's projection helper uses the float32 machine epsilon even for
    # float64 audit tensors, so its expected numerical floor is about 1e-7.
    passed = (
        max_projection_error < 2e-6
        and min_canvas_iou > 0.995
        and all(abs(test["rotation_determinant"] - 1.0) < 1e-5 for test in all_camera_tests)
        and all(test["all_points_in_front"] for test in all_camera_tests)
    )
    summary = {
        "audit": "mvsplat_uco3d_camera_canvas_v1",
        "internal_only": True,
        "test_split_accessed": False,
        "uses_depth_or_point_cloud": False,
        "source_size": args.source_size,
        "native_size": args.native_size,
        "camera_convention": "uCO3D OpenCV W2C -> inverse -> MVSplat OpenCV C2W",
        "intrinsics_convention": "pixel K divided by full square canvas width/height",
        "resize_contract": "518 square canvas bilinear RGB to 256; nearest valid mask; padding excluded",
        "depth_range_contract": "released re10k checkpoint fixed near=1, far=100; no metric tuning",
        "max_projection_error_normalized": max_projection_error,
        "min_valid_canvas_roundtrip_iou": min_canvas_iou,
        "passed": passed,
        "splits": results,
    }
    (args.output / "camera_canvas_audit.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not passed:
        raise SystemExit("MVSplat camera/canvas audit failed; blind evaluation is blocked")


if __name__ == "__main__":
    main()
