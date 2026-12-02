#!/usr/bin/env python3
"""Audit target-camera extrapolation and Teacher/VGGT gauge consistency.

This is an internal-validation-only diagnostic.  It never reads the sealed
test split and performs no optimisation.  Two independent questions are
measured:

1. Does the Sim(3) fitted from condition cameras preserve native uCO3D pixel
   projections after moving cameras/points into the VGGT gauge?
2. After putting a joint condition+target VGGT prediction in the same gauge as
   the condition-only prediction, how far is its target pose from the mapped
   uCO3D target pose?
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT), str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR),
    "/root/vggt", "/root/genvggt360/vendor",
]

from completion_head import predicted_foreground_probability
from gaussian_render_helpers import prepare_cameras
from surface_split_vggt_adapter import canonical_visible_features
from train_adapointr_vggt_gaussian_bridge import load_vggt
from train_anisotropic_real_k import (
    align_dataset_cameras,
    camera_centres,
    dataset_cameras,
    forward_real_k,
    pose_constrained_camera_similarity,
)
from train_geodiff_vggt_stage1 import scene_gaussians
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=10)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 2, 4, 8])
    return parser.parse_args()


def transform_extrinsics(extrinsics, scale, rotation, translation):
    centres = camera_centres(extrinsics)
    mapped_centres = scale * (centres @ rotation.T) + translation
    mapped_rotations = extrinsics[:, :3, :3] @ rotation.T
    mapped_translation = -(
        mapped_rotations @ mapped_centres[..., None]
    ).squeeze(-1)
    return torch.cat((mapped_rotations, mapped_translation[..., None]), dim=-1)


def rotation_error_degrees(left, right):
    relative = left[:, :3, :3] @ right[:, :3, :3].transpose(1, 2)
    cosine = ((relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1.0) / 2.0).clamp(-1, 1)
    return torch.rad2deg(torch.acos(cosine))


def project(points, extrinsic, intrinsic):
    camera = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
    z = camera[:, 2]
    safe = z.clamp_min(1e-6)
    u = intrinsic[0, 0] * camera[:, 0] / safe + intrinsic[0, 2]
    v = intrinsic[1, 1] * camera[:, 1] / safe + intrinsic[1, 2]
    return torch.stack((u, v), dim=-1), z


def canonical_probe_points(centre, radius):
    axes = torch.eye(3, device=centre.device, dtype=centre.dtype)
    directions = torch.cat((axes, -axes), dim=0)
    diagonals = torch.tensor(
        [[x, y, z] for x in (-1., 1.) for y in (-1., 1.) for z in (-1., 1.)],
        device=centre.device, dtype=centre.dtype,
    )
    diagonals = F.normalize(diagonals, dim=-1)
    return torch.cat((centre[None], centre[None] + radius * torch.cat((directions, diagonals), 0)), 0)


def frame_from_prediction(prediction, valid, count):
    foreground = predicted_foreground_probability(prediction, valid, count)
    base = scene_gaussians(prediction, valid)
    _, frame, metrics = canonical_visible_features(base, foreground, valid, count, 4096)
    return frame, metrics


def stats(values):
    values = np.asarray([v for v in values if np.isfinite(v)], dtype=np.float64)
    if len(values) == 0:
        return {"count": 0}
    return {
        "count": int(len(values)), "mean": float(values.mean()),
        "median": float(np.median(values)), "p95": float(np.quantile(values, .95)),
        "max": float(values.max()),
    }


def aggregate(rows):
    result = {}
    keys = [
        "condition_rotation_deg", "condition_centre_radius",
        "object_centre_radius", "target_rotation_deg",
        "target_centre_radius", "target_reprojection_diag",
        "target_fx_relative", "target_fy_relative",
        "sim3_projection_mean_px", "sim3_projection_max_px",
    ]
    for k in sorted({int(row["K"]) for row in rows}):
        subset = [row for row in rows if int(row["K"]) == k]
        result[str(k)] = {key: stats([row[key] for row in subset]) for key in keys}
    return result


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed test split guard is not active")
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    validation = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [validation[name] for name in selected["validation"]][: args.max_scenes]

    args.output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    model = load_vggt(args.stage2a, device)
    adapter = UCO3DRealKAdapter(
        args.uco3d_root, records, load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop", long_side=518, patch_size=14,
        minimum_short_side=168,
    )

    rows = []
    total = len(records) * len(args.condition_counts)
    done = 0
    for scene_index, record in enumerate(records):
        for k in args.condition_counts:
            done += 1
            step = int(config["validation_step_base"]) + scene_index * 4 + int(k)
            policy = "distributed" if (scene_index + int(k)) % 2 == 0 else "clustered"
            sample = adapter.load_sample(
                record, step=step, condition_count=int(k),
                target_count=int(config["target_views"]), policy=policy,
            )
            source_hw = tuple(int(v) for v in sample["input"].shape[-2:])
            with torch.inference_mode():
                condition_prediction, _ = forward_real_k(model, sample["input"], device, dtype)
                condition_frame, _ = frame_from_prediction(
                    condition_prediction, sample["valid"], int(k)
                )
                mapped_target, dataset_target_k, alignment, similarity = align_dataset_cameras(
                    condition_prediction, sample, condition_frame, device,
                    return_similarity=True,
                    mode=str(config.get("camera_alignment_mode", "hybrid_pose_condition_sim3")),
                )

                all_images = torch.cat((sample["input"], sample["target_gt"]), dim=0)
                all_valid = torch.cat((sample["valid"], sample["target_valid"]), dim=0)
                joint_prediction, _ = forward_real_k(model, all_images, device, dtype)
                joint_extrinsics, joint_intrinsics, _ = prepare_cameras(
                    joint_prediction, source_hw, source_hw=source_hw
                )
                joint_frame, _ = frame_from_prediction(
                    joint_prediction, all_valid, len(all_images)
                )
                condition_extrinsics, _, _ = prepare_cameras(
                    condition_prediction, source_hw, source_hw=source_hw
                )
                gauge_q, gauge_s, gauge_t, _, _ = pose_constrained_camera_similarity(
                    condition_extrinsics, joint_extrinsics[:int(k)],
                    joint_frame.centre, condition_frame.centre,
                )
                joint_target = transform_extrinsics(
                    joint_extrinsics[int(k):], gauge_s, gauge_q, gauge_t
                )

                target_rot = rotation_error_degrees(mapped_target, joint_target)
                target_centre = torch.linalg.vector_norm(
                    camera_centres(mapped_target) - camera_centres(joint_target), dim=-1
                ) / condition_frame.radius.clamp_min(1e-6)
                points = canonical_probe_points(condition_frame.centre, condition_frame.radius)
                reprojections = []
                for slot in range(len(mapped_target)):
                    left_uv, left_z = project(points, mapped_target[slot], dataset_target_k[slot])
                    right_uv, right_z = project(points, joint_target[slot], joint_intrinsics[int(k)+slot])
                    active = (left_z > 1e-4) & (right_z > 1e-4)
                    if active.any():
                        diag = math.hypot(*source_hw)
                        reprojections.append(float(
                            torch.linalg.vector_norm(left_uv[active] - right_uv[active], dim=-1).mean() / diag
                        ))

                native_target, native_k = dataset_cameras(sample["target_views"], source_hw)
                native_target, native_k = native_target.to(device), native_k.to(device)
                teacher = sample["teacher_object_gaussians"]
                teacher_points = teacher.means.to(device)
                if len(teacher_points) > 2048:
                    index = torch.linspace(0, len(teacher_points)-1, 2048, device=device).long()
                    teacher_points = teacher_points[index]
                mapped_points = (
                    similarity["scale"].to(device) *
                    (teacher_points @ similarity["rotation"].to(device).T)
                    + similarity["translation"].to(device)
                )
                closure = []
                for slot in range(len(native_target)):
                    native_uv, native_z = project(teacher_points, native_target[slot], native_k[slot])
                    mapped_uv, mapped_z = project(mapped_points, mapped_target[slot], dataset_target_k[slot])
                    active = (native_z > 1e-4) & (mapped_z > 1e-4)
                    closure.append(torch.linalg.vector_norm(native_uv[active] - mapped_uv[active], dim=-1))
                closure = torch.cat(closure) if closure else torch.zeros(1, device=device)

            fx_rel = ((dataset_target_k[:, 0, 0] - joint_intrinsics[int(k):, 0, 0]).abs()
                      / dataset_target_k[:, 0, 0].clamp_min(1e-6))
            fy_rel = ((dataset_target_k[:, 1, 1] - joint_intrinsics[int(k):, 1, 1]).abs()
                      / dataset_target_k[:, 1, 1].clamp_min(1e-6))
            row = {
                "scene": record["sequence_name"], "K": int(k),
                "condition_rotation_deg": float(alignment["condition_rotation_alignment_deg"]),
                "condition_centre_radius": float(alignment["condition_centre_alignment_error"] / condition_frame.radius),
                "object_centre_radius": float(alignment["object_centre_alignment_error"] / condition_frame.radius),
                "target_rotation_deg": float(target_rot.mean()),
                "target_centre_radius": float(target_centre.mean()),
                "target_reprojection_diag": float(np.mean(reprojections)) if reprojections else float("nan"),
                "target_fx_relative": float(fx_rel.mean()),
                "target_fy_relative": float(fy_rel.mean()),
                "sim3_projection_mean_px": float(closure.mean()),
                "sim3_projection_max_px": float(closure.max()),
                "similarity_scale": float(similarity["scale"]),
            }
            rows.append(row)
            (args.output / "rows.partial.json").write_text(json.dumps(rows, indent=2) + "\n")
            print(
                f"[audit {done}/{total}] scene={row['scene']} K={k} "
                f"cond_rot={row['condition_rotation_deg']:.2f}deg "
                f"target_rot={row['target_rotation_deg']:.2f}deg "
                f"target_c={row['target_centre_radius']:.3f}r "
                f"reproj={100*row['target_reprojection_diag']:.2f}%diag "
                f"closure={row['sim3_projection_mean_px']:.5f}px",
                flush=True,
            )
            torch.cuda.empty_cache()

    summary = {
        "audit": "vggt_target_camera_gauge_v1", "completed": True,
        "validation_scenes": len(records), "rows": len(rows),
        "camera_alignment_mode": str(config.get("camera_alignment_mode")),
        "aggregate": aggregate(rows), "test_split_accessed": False,
        "interpretation": {
            "sim3_projection_px": "algebraic coordinate-transform closure; should be near zero",
            "target_pose": "mapped dataset target pose versus joint-image VGGT target pose after gauge matching",
        },
    }
    (args.output / "rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
