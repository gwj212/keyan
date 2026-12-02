#!/usr/bin/env python3
"""Frozen AdaPoinTr transfer gate on visibility-masked uCO3D Teacher centres.

This is deliberately a centre-completion test only.  It does not touch the
blind split and does not change the accepted local Gaussian decoder.  The
question is whether a public shape-completion prior produces missing surface
centres that cover the complete Teacher object better than simply repeating
the visible input centres.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from audit_teacher_local_token_oracle import farthest_points
from teacher_3d_complement import deterministic_spatial_sample, projected_visibility
from train_anisotropic_real_k import dataset_cameras
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-checkpoint", type=Path)
    parser.add_argument("--real-camera-canonical", action="store_true")
    parser.add_argument("--teacher-visibility-size", type=int, default=160)
    parser.add_argument("--record-offset", type=int, default=300)
    return parser.parse_args()


def fibonacci_viewmats(count: int, device):
    index = torch.arange(count, device=device, dtype=torch.float32)
    golden = torch.pi * (3.0 - torch.sqrt(torch.tensor(5.0, device=device)))
    y = 1.0 - 2.0 * (index + 0.5) / count
    radius = torch.sqrt((1 - y.square()).clamp_min(0))
    positions = 4.0 * torch.stack(
        (radius * torch.cos(golden * index), y, radius * torch.sin(golden * index)), dim=-1
    )
    forward = F.normalize(-positions, dim=-1)
    up = torch.tensor([0.0, 1.0, 0.0], device=device).expand_as(forward).clone()
    parallel = torch.abs((forward * up).sum(-1)) > 0.95
    up[parallel] = torch.tensor([1.0, 0.0, 0.0], device=device)
    right = F.normalize(torch.cross(forward, up, dim=-1), dim=-1)
    down = torch.cross(forward, right, dim=-1)
    rotation = torch.stack((right, down, forward), dim=1)
    translation = -(rotation @ positions[..., None])[..., 0]
    viewmats = torch.eye(4, device=device)[None].repeat(count, 1, 1)
    viewmats[:, :3, :3] = rotation
    viewmats[:, :3, 3] = translation
    return viewmats


@torch.no_grad()
def visible_points(target, viewmats, count, size=196, cell_size=4):
    xyz = target[:, :3]
    scales = torch.exp(target[:, 3:6]).amax(-1).clamp(1e-4, 0.25)
    grid = (size + cell_size - 1) // cell_size
    focal = 0.8 * size
    masks = []
    for view in viewmats[:count]:
        camera = xyz @ view[:3, :3].T + view[:3, 3]
        depth = camera[:, 2]
        px = focal * camera[:, 0] / depth.clamp_min(1e-6) + size / 2
        py = focal * camera[:, 1] / depth.clamp_min(1e-6) + size / 2
        x = torch.floor(px / cell_size).long()
        y = torch.floor(py / cell_size).long()
        valid = (depth > 0.01) & (x >= 0) & (x < grid) & (y >= 0) & (y < grid)
        cell = y * grid + x
        zbuffer = torch.full((grid * grid,), float("inf"), device=xyz.device)
        zbuffer.scatter_reduce_(0, cell[valid], depth[valid], reduce="amin", include_self=True)
        safe = cell.clamp(0, grid * grid - 1)
        tolerance = torch.maximum(2.0 * scales, 0.005 * depth.clamp_min(0))
        masks.append(valid & (depth <= zbuffer[safe] + tolerance))
    return torch.stack(masks).any(0)


@torch.no_grad()
def sample_input(points, count=2048):
    if len(points) >= count:
        return points[farthest_points(points, count)]
    repeats = (count + len(points) - 1) // len(points)
    return points.repeat(repeats, 1)[:count]


@torch.no_grad()
def nearest_distances(source, target, chunk=512):
    rows = []
    for start in range(0, len(source), chunk):
        rows.append(torch.cdist(source[start : start + chunk], target).min(-1).values)
    return torch.cat(rows)


@torch.no_grad()
def metrics(prediction, target, visible):
    precision = nearest_distances(prediction, target)
    coverage = nearest_distances(target, prediction)
    hidden = nearest_distances(target, visible) > 0.02
    hidden_coverage = coverage[hidden] if bool(hidden.any()) else coverage
    return {
        "chamfer_l1": float(precision.mean() + coverage.mean()),
        "precision_mean": float(precision.mean()),
        "coverage_mean": float(coverage.mean()),
        "coverage_p95": float(torch.quantile(coverage, 0.95)),
        "hidden_coverage_mean": float(hidden_coverage.mean()),
        "hidden_coverage_p95": float(torch.quantile(hidden_coverage, 0.95)),
        "fscore_002": float(
            2 * (precision < 0.02).float().mean() * (coverage < 0.02).float().mean()
            / ((precision < 0.02).float().mean() + (coverage < 0.02).float().mean()).clamp_min(1e-8)
        ),
        "fscore_005": float(
            2 * (precision < 0.05).float().mean() * (coverage < 0.05).float().mean()
            / ((precision < 0.05).float().mean() + (coverage < 0.05).float().mean()).clamp_min(1e-8)
        ),
    }


def aggregate(rows, prefix):
    keys = [key for key in rows[0] if key.startswith(prefix)]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    records = [by_name[name] for name in selected["validation"]]
    dataset = None
    adapter = None
    if args.real_camera_canonical:
        adapter = UCO3DRealKAdapter(
            args.uco3d_root, records, load_teacher_gaussians=True,
            preprocess_mode="vggt_long_side_crop", long_side=518,
            patch_size=14, minimum_short_side=168,
        )
    else:
        dataset = TeacherObjectDataset(
            args.uco3d_root, records,
            args.selection_run_dir / "frozen_protocol_subset_lists.json"
        )

    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils.") or name == "models":
            del sys.modules[name]
    sys.path.insert(0, str(args.pointr_root))
    pointr_utils = types.ModuleType("utils")
    pointr_utils.__path__ = [str(args.pointr_root / "utils")]
    pointr_utils.__package__ = "utils"
    sys.modules["utils"] = pointr_utils
    os.chdir(args.pointr_root)
    from utils.config import cfg_from_yaml_file
    from models import build_model_from_cfg

    config = cfg_from_yaml_file(str(args.pointr_root / "cfgs/ShapeNet55_models/AdaPoinTr.yaml"))
    model = build_model_from_cfg(config.model)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw_state = checkpoint.get("base_model", checkpoint.get("model"))
    if raw_state is None:
        raise RuntimeError("checkpoint has neither base_model nor model state")
    state = {key.replace("module.", ""): value for key, value in raw_state.items()}
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda:0")
    model.to(device).eval()
    baseline_model = None
    if args.baseline_checkpoint is not None:
        baseline_model = build_model_from_cfg(config.model)
        baseline_checkpoint = torch.load(
            args.baseline_checkpoint, map_location="cpu", weights_only=False
        )
        baseline_raw = baseline_checkpoint.get(
            "base_model", baseline_checkpoint.get("model")
        )
        baseline_state = {
            key.replace("module.", ""): value for key, value in baseline_raw.items()
        }
        baseline_model.load_state_dict(baseline_state, strict=True)
        baseline_model.to(device).eval()
    viewmats = fibonacci_viewmats(8, device)

    rows = []
    for scene_index, record in enumerate(records):
        for k in (1, 2, 4, 8):
            if args.real_camera_canonical:
                loaded = None
                visible_mask = None
                for attempt in range(8):
                    step = (
                        930000 + (args.record_offset + scene_index) * 4
                        + k + attempt * 1009
                    )
                    policy = (
                        "distributed" if (args.record_offset + scene_index + k + attempt) % 2 == 0
                        else "clustered"
                    )
                    loaded = adapter.load_sample(
                        record, step=step, condition_count=k,
                        target_count=1, policy=policy,
                    )
                    teacher = loaded["teacher_object_gaussians"]
                    xyz_native = teacher.means.to(device).float()
                    opacity = torch.sigmoid(teacher.opacities.flatten()).to(device)
                    active = torch.isfinite(xyz_native).all(dim=1) & (opacity > 0.02)
                    if getattr(teacher, "fg_mask", None) is not None:
                        active &= teacher.fg_mask.to(device).bool()
                    visibility_mask, _ = projected_visibility(
                        teacher, loaded["condition_uco3d_cameras"],
                        args.teacher_visibility_size, device,
                    )
                    visible_mask = active & visibility_mask.any(dim=0)
                    if int(visible_mask.sum()) >= 32:
                        break
                if visible_mask is None or int(visible_mask.sum()) < 32:
                    raise RuntimeError(
                        f"no foreground-bearing input for {record['sequence_name']} K={k}"
                    )
                source_hw = tuple(int(value) for value in loaded["input"].shape[-2:])
                first_camera, _ = dataset_cameras(
                    loaded["condition_views"][:1], source_hw
                )
                first_rotation = first_camera[0, :3, :3].to(device)
                xyz = xyz_native[active] @ first_rotation.T
                visible = xyz_native[visible_mask] @ first_rotation.T
                full_indices = torch.arange(len(xyz), device=device)
                full_indices = deterministic_spatial_sample(
                    xyz, full_indices, 8192
                )
                if len(full_indices) < 8192:
                    repeats = (8192 + len(full_indices) - 1) // max(len(full_indices), 1)
                    full_indices = full_indices.repeat(repeats)[:8192]
                xyz = xyz[full_indices]
            else:
                target = prepare_object(dataset.load(record), 8192).to(device)
                xyz = target[:, :3]
                visibility_mask = visible_points(target, viewmats, k)
                visible = xyz[visibility_mask]
            input_points = sample_input(visible, 2048)
            center = input_points.mean(0)
            radius = torch.linalg.vector_norm(input_points - center, dim=-1).amax().clamp_min(1e-5)
            normalized = (input_points - center) / radius
            normalized_target = (xyz - center) / radius
            prediction = model(normalized[None])[-1][0]
            baseline_prediction = (
                baseline_model(normalized[None])[-1][0]
                if baseline_model is not None else None
            )
            normalized_visible = (visible - center) / radius
            visible_baseline = sample_input(normalized_visible, 8192)
            # Deployment contract: never replace an observed surface centre.
            # AdaPoinTr contributes only candidates outside the measured
            # visible support; the local Gaussian decoder will later attach
            # splats to these gated missing centres.
            predicted_to_visible = nearest_distances(prediction, normalized_visible)
            completion = prediction[predicted_to_visible > 0.02]
            hybrid = torch.cat((normalized_visible, completion), dim=0)
            model_metrics = metrics(prediction, normalized_target, normalized_visible)
            baseline_metrics = metrics(
                visible_baseline, normalized_target, normalized_visible
            )
            hybrid_metrics = metrics(hybrid, normalized_target, normalized_visible)
            row = {
                "scene": record["sequence_name"], "K": k,
                "visible_count": int(len(visible)),
                "gated_completion_count": int(len(completion)),
                **{f"adapointr_{key}": value for key, value in model_metrics.items()},
                **{f"visible_only_{key}": value for key, value in baseline_metrics.items()},
                **{f"gated_hybrid_{key}": value for key, value in hybrid_metrics.items()},
            }
            if baseline_prediction is not None:
                baseline_prior_metrics = metrics(
                    baseline_prediction, normalized_target, normalized_visible
                )
                row.update({
                    f"official_{key}": value
                    for key, value in baseline_prior_metrics.items()
                })
            rows.append(row)
            print(
                f"[eval {scene_index+1}/{len(records)}] {row['scene']} K={k} "
                f"visible={row['visible_count']} hidden_cov="
                f"{row['visible_only_hidden_coverage_mean']:.4f}->"
                f"{row['adapointr_hidden_coverage_mean']:.4f}", flush=True,
            )

    by_k = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in rows if row["K"] == k]
        by_k[str(k)] = {
            "adapointr": aggregate(subset, "adapointr_"),
            "visible_only": aggregate(subset, "visible_only_"),
            "gated_hybrid": aggregate(subset, "gated_hybrid_"),
            "mean_gated_completion_count": float(np.mean([row["gated_completion_count"] for row in subset])),
        }
        if args.baseline_checkpoint is not None:
            by_k[str(k)]["official"] = aggregate(subset, "official_")
    payload = {
        "method": "frozen_official_AdaPoinTr_ShapeNet55",
        "official_commit": "4603257ed3db9e7dad349b712e1b2fe0da207015",
        "checkpoint_sha256": "66e22112aa43e74cd0716012201ea40bda0492e8163897e6e45102e86cb781b7",
        "validation_scenes": len(records), "by_k": by_k, "rows": rows,
        "real_camera_first_view_canonical": args.real_camera_canonical,
        "inference_camera_required": False if args.real_camera_canonical else None,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[complete] " + json.dumps(by_k), flush=True)


if __name__ == "__main__":
    main()
