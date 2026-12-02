#!/usr/bin/env python3
"""N1: oracle-free Teacher-space local-surface token completion.

The accepted local Gaussian decoder is reused unchanged.  Frozen, adapted
AdaPoinTr predictions are treated only as coarse proposals.  A rectified-flow
Transformer refines those proposals into missing surface-token centres and
predicts existence/radius while visible tokens are copied exactly.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from evaluate_adapointr_teacher_centers import fibonacci_viewmats, visible_points
from surface_token_rectified_flow import SurfaceTokenRectifiedFlow
from teacher_masked_local_surface_completion import TeacherMaskedLocalSurfaceCompletion
from train_teacher_gaussian_patch_autoencoder import (
    TeacherObjectDataset,
    filter_official_foreground_records,
    prepare_object,
    write_subset,
)
from train_teacher_local_surface_autoencoder import build_groups, rasterize, render_loss
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--adapointr-checkpoint", type=Path, required=True)
    parser.add_argument("--local-decoder-checkpoint", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--visualize-checkpoint", type=Path)
    parser.add_argument("--visual-output", type=Path)
    parser.add_argument("--visual-scenes", nargs="*", default=[])
    parser.add_argument("--full-train-protocol", action="store_true")
    parser.add_argument("--initialize", type=Path)
    return parser.parse_args()


def save_render_panel(path, teacher, visible, completed, scene, k, metrics):
    """Save six canonical views without GT compositing or background copying."""
    from PIL import Image, ImageDraw

    teacher_rgb, teacher_alpha = teacher
    visible_rgb, visible_alpha = visible
    completed_rgb, completed_alpha = completed
    teacher_rgb = teacher_rgb.detach().cpu().clamp(0, 1)
    visible_rgb = visible_rgb.detach().cpu().clamp(0, 1)
    completed_rgb = completed_rgb.detach().cpu().clamp(0, 1)
    teacher_alpha = teacher_alpha.detach().cpu().clamp(0, 1)
    visible_alpha = visible_alpha.detach().cpu().clamp(0, 1)
    completed_alpha = completed_alpha.detach().cpu().clamp(0, 1)
    size = teacher_rgb.shape[1]
    columns = [
        "Teacher object", "Visible-only", "Flow completion",
        "Visible error x4", "Completed error x4",
        "Teacher alpha", "Visible alpha", "Completed alpha",
    ]
    header, left = 54, 54
    canvas = Image.new("RGB", (left + len(columns) * size, header + 6 * size), "white")
    draw = ImageDraw.Draw(canvas)
    delta_siou = metrics["completed_soft_alpha_iou"] - metrics["visible_soft_alpha_iou"]
    delta_rgb = metrics["visible_render_rgb_object"] - metrics["completed_render_rgb_object"]
    draw.text((6, 4), f"scene={scene} K={k}  dSoftIoU={delta_siou:+.4f}  dRGB-L1={delta_rgb:+.4f}", fill="black")
    for index, name in enumerate(columns):
        draw.text((left + index * size + 4, 30), name, fill="black")

    def rgb_image(value):
        array = (value * 255).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="RGB")

    def alpha_image(value):
        value = value[..., 0]
        array = (value * 255).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="L").convert("RGB")

    for view in range(6):
        visible_error = (teacher_rgb[view] - visible_rgb[view]).abs().mean(-1).mul(4).clamp(0, 1)
        completed_error = (teacher_rgb[view] - completed_rgb[view]).abs().mean(-1).mul(4).clamp(0, 1)
        def error_image(value):
            heat = torch.stack((value, value * 0.20, torch.zeros_like(value)), dim=-1)
            return rgb_image(heat)
        images = [
            rgb_image(teacher_rgb[view]), rgb_image(visible_rgb[view]),
            rgb_image(completed_rgb[view]), error_image(visible_error),
            error_image(completed_error), alpha_image(teacher_alpha[view]),
            alpha_image(visible_alpha[view]), alpha_image(completed_alpha[view]),
        ]
        y = header + view * size
        draw.text((4, y + 4), f"view {view}", fill="black")
        for column, image in enumerate(images):
            canvas.paste(image, (left + column * size, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


@torch.no_grad()
def nearest_distance(source, target, chunk=512):
    if len(source) == 0:
        return torch.empty(0, device=target.device)
    if len(target) == 0:
        return torch.full((len(source),), float("inf"), device=source.device)
    return torch.cat([
        torch.cdist(source[start : start + chunk], target).min(-1).values
        for start in range(0, len(source), chunk)
    ])


@torch.no_grad()
def set_metrics(prediction, complete, visible, hidden):
    precision = nearest_distance(prediction, complete)
    coverage = nearest_distance(complete, prediction)
    hidden_precision = nearest_distance(prediction, hidden)
    hidden_coverage = nearest_distance(hidden, prediction)

    def fscore(p, c, threshold):
        if len(p) == 0 or len(c) == 0:
            return 0.0
        pp = (p < threshold).float().mean()
        rr = (c < threshold).float().mean()
        return float(2 * pp * rr / (pp + rr).clamp_min(1e-8))

    visible_hidden = nearest_distance(hidden, visible)
    return {
        "precision_mean": float(precision.mean()) if len(precision) else 1.0,
        "coverage_mean": float(coverage.mean()) if len(coverage) else 1.0,
        "hidden_precision_mean": float(hidden_precision.mean()) if len(hidden_precision) else 1.0,
        "hidden_coverage_mean": float(hidden_coverage.mean()) if len(hidden_coverage) else 0.0,
        "hidden_coverage_p95": float(torch.quantile(hidden_coverage, 0.95)) if len(hidden_coverage) else 0.0,
        "visible_only_hidden_coverage_mean": float(visible_hidden.mean()) if len(visible_hidden) else 0.0,
        "hidden_fscore_002": fscore(hidden_precision, hidden_coverage, 0.02),
        "hidden_fscore_005": fscore(hidden_precision, hidden_coverage, 0.05),
    }


@torch.no_grad()
def known_free_mask(candidates, observed, viewmats, k, tolerance=0.02, size=128, cell=4):
    """Return proposals lying in measured free space before an observed surface."""
    grid = (size + cell - 1) // cell
    focal = 0.8 * size
    known_free = torch.zeros(len(candidates), device=candidates.device, dtype=torch.bool)
    for view in viewmats[:k]:
        obs_camera = observed @ view[:3, :3].T + view[:3, 3]
        obs_depth = obs_camera[:, 2]
        obs_x = torch.floor((focal * obs_camera[:, 0] / obs_depth.clamp_min(1e-6) + size / 2) / cell).long()
        obs_y = torch.floor((focal * obs_camera[:, 1] / obs_depth.clamp_min(1e-6) + size / 2) / cell).long()
        obs_valid = (obs_depth > 0.01) & (obs_x >= 0) & (obs_x < grid) & (obs_y >= 0) & (obs_y < grid)
        obs_index = obs_y * grid + obs_x
        zbuffer = torch.full((grid * grid,), float("inf"), device=candidates.device)
        zbuffer.scatter_reduce_(0, obs_index[obs_valid], obs_depth[obs_valid], reduce="amin", include_self=True)

        camera = candidates @ view[:3, :3].T + view[:3, 3]
        depth = camera[:, 2]
        x = torch.floor((focal * camera[:, 0] / depth.clamp_min(1e-6) + size / 2) / cell).long()
        y = torch.floor((focal * camera[:, 1] / depth.clamp_min(1e-6) + size / 2) / cell).long()
        valid = (depth > 0.01) & (x >= 0) & (x < grid) & (y >= 0) & (y < grid)
        index = (y * grid + x).clamp(0, grid * grid - 1)
        measured = torch.isfinite(zbuffer[index])
        known_free |= valid & measured & (depth < zbuffer[index] - tolerance)
    return known_free


@torch.no_grad()
def greedy_assignment(proposals, hidden, allowed):
    """Approximate one-to-one proposal/hidden-token correspondence."""
    count = len(proposals)
    target = proposals.clone()
    exists = torch.zeros(count, device=proposals.device)
    target_index = torch.full((count,), -1, device=proposals.device, dtype=torch.long)
    if len(hidden) == 0 or not bool(allowed.any()):
        return target, exists, target_index
    safe_indices = torch.nonzero(allowed, as_tuple=False)[:, 0]
    cost = torch.cdist(proposals[safe_indices], hidden)
    neighbours = min(8, cost.shape[1])
    values, indices = torch.topk(cost, neighbours, dim=1, largest=False)
    edges = []
    for rank in range(neighbours):
        order = torch.argsort(values[:, rank])
        for local_candidate in order.tolist():
            edges.append((
                float(values[local_candidate, rank]),
                int(safe_indices[local_candidate]),
                int(indices[local_candidate, rank]),
            ))
    edges.sort(key=lambda row: row[0])
    used_candidate = set()
    used_target = set()
    maximum = min(len(safe_indices), len(hidden))
    for _, candidate_index, hidden_index in edges:
        if candidate_index in used_candidate or hidden_index in used_target:
            continue
        used_candidate.add(candidate_index)
        used_target.add(hidden_index)
        target[candidate_index] = hidden[hidden_index]
        target_index[candidate_index] = hidden_index
        exists[candidate_index] = 1.0
        if len(used_candidate) >= maximum:
            break
    return target, exists, target_index


def prediction_from_grouped(grouped):
    mapping = {
        "xyz": (0, 3), "log_scale": (3, 6), "opacity": (6, 7),
        "rgb": (7, 10), "quaternion": (10, 14),
    }
    result = {}
    for name, (start, end) in mapping.items():
        value = grouped[..., start:end][None]
        result[f"{name}_grouped"] = value
        result[name] = value.reshape(1, -1, value.shape[-1])
    return result


def combine_visible_generated(visible_grouped, generated, accepted, candidate_offset):
    mapping = {
        "xyz": (0, 3), "log_scale": (3, 6), "opacity": (6, 7),
        "rgb": (7, 10), "quaternion": (10, 14),
    }
    result = {}
    for name, (start, end) in mapping.items():
        fixed = visible_grouped[..., start:end]
        candidate = generated[f"{name}_grouped"][0, candidate_offset:][accepted]
        value = torch.cat((fixed, candidate), dim=0)[None]
        result[f"{name}_grouped"] = value
        result[name] = value.reshape(1, -1, value.shape[-1])
    return result


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke_only:
        config.update(
            maximum_steps=2, minimum_steps=0, validation_every=1,
            checkpoint_every=1, candidate_count=128, visible_context_count=128,
            validation_hypotheses=1, render_validation_scenes=2,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    train_lookup = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    val_lookup = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = (
        list(protocol["train_scenes"])
        if args.full_train_protocol
        else [train_lookup[name] for name in selected["train"]]
    )
    val_records = [val_lookup[name] for name in selected["validation"]]
    if args.visualize_checkpoint:
        if not args.visual_scenes:
            raise ValueError("--visual-scenes is required with --visualize-checkpoint")
        requested = set(args.visual_scenes)
        missing = requested - set(val_lookup)
        if missing:
            raise ValueError(f"visual scenes are not internal validation scenes: {sorted(missing)}")
        train_records = []
        val_records = [val_lookup[name] for name in args.visual_scenes]
    if args.smoke_only:
        train_records, val_records = train_records[:4], val_records[:2]

    train_records, excluded_train = filter_official_foreground_records(
        args.uco3d_root, train_records,
    )
    val_records, excluded_validation = filter_official_foreground_records(
        args.uco3d_root, val_records,
    )
    foreground_audit = {
        "policy": "official_fg_mask_only",
        "minimum_foreground_gaussians": 64,
        "train_valid": len(train_records),
        "validation_valid": len(val_records),
        "train_excluded": excluded_train,
        "validation_excluded": excluded_validation,
        "fallback_used": False,
        "test_split_accessed": False,
    }
    (args.output / "official_foreground_mask_audit.json").write_text(
        json.dumps(foreground_audit, indent=2) + "\n"
    )
    print(
        f"[fg-mask-audit] train_valid={len(train_records)} "
        f"train_excluded={len(excluded_train)} "
        f"validation_valid={len(val_records)} "
        f"validation_excluded={len(excluded_validation)} fallback=disabled",
        flush=True,
    )
    records = train_records + val_records
    if args.full_train_protocol:
        subset_file = args.output / "frozen_protocol_subset_lists.json"
        write_subset(subset_file, records)
        (args.output / "selected_protocol_records.json").write_text(json.dumps({
            "train": [row["sequence_name"] for row in train_records],
            "validation": [row["sequence_name"] for row in val_records],
            "test_split_accessed": False,
        }, indent=2) + "\n")
    else:
        subset_file = args.selection_run_dir / "frozen_protocol_subset_lists.json"
    dataset = TeacherObjectDataset(
        args.uco3d_root, records, subset_file,
    )

    # Load official AdaPoinTr in an isolated top-level package namespace.
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils.") or name == "models":
            del sys.modules[name]
    sys.path.insert(0, str(args.pointr_root))
    pointr_utils = types.ModuleType("utils")
    pointr_utils.__path__ = [str(args.pointr_root / "utils")]
    pointr_utils.__package__ = "utils"
    sys.modules["utils"] = pointr_utils
    old_cwd = Path.cwd()
    os.chdir(args.pointr_root)
    from pointnet2_ops import pointnet2_utils
    from utils.config import cfg_from_yaml_file
    from models import build_model_from_cfg
    official_config = cfg_from_yaml_file("cfgs/ShapeNet55_models/AdaPoinTr.yaml")
    adapointr = build_model_from_cfg(official_config.model)
    checkpoint = torch.load(args.adapointr_checkpoint, map_location="cpu", weights_only=False)
    raw_state = checkpoint.get("base_model", checkpoint.get("model"))
    adapointr.load_state_dict({key.replace("module.", ""): value for key, value in raw_state.items()}, strict=True)
    os.chdir(old_cwd)

    device = torch.device("cuda:0")
    adapointr.to(device).eval().requires_grad_(False)
    views = fibonacci_viewmats(8, device)
    candidate_count = int(config["candidate_count"])
    visible_context_count = int(config["visible_context_count"])
    groups, slots = int(config["groups"]), int(config["slots_per_group"])

    @torch.no_grad()
    def fps(points, count):
        if len(points) >= count:
            index = pointnet2_utils.furthest_point_sample(points[None].contiguous(), count)[0].long()
            return points[index], index
        repeats = (count + len(points) - 1) // max(len(points), 1)
        index = torch.arange(len(points), device=points.device).repeat(repeats)[:count]
        return points[index], index

    cache = {}
    runtime_excluded = []
    train_names_before_cache = {row["sequence_name"] for row in train_records}
    validation_names_before_cache = {row["sequence_name"] for row in val_records}
    cache_started = time.perf_counter()
    for record_index, record in enumerate(records):
        target = prepare_object(dataset.load(record), groups * slots)
        if target is None:
            sequence_name = record["sequence_name"]
            split = (
                "train" if sequence_name in train_names_before_cache
                else "validation" if sequence_name in validation_names_before_cache
                else "unknown"
            )
            runtime_excluded.append({
                "sequence_name": sequence_name,
                "split": split,
                "reason": "insufficient_active_official_foreground_after_load",
                "minimum_required": 64,
            })
            print(
                f"[cache-skip {record_index+1}/{len(records)}] "
                f"scene={sequence_name} split={split} "
                "reason=insufficient_active_official_foreground_after_load",
                flush=True,
            )
            continue
        grouped = build_groups(target.to(device), groups, slots)
        local_features = grouped["local_features"].to(device)
        centers = grouped["centers"].to(device)
        radii = grouped["radii"].to(device)
        target_grouped = grouped["target_grouped"].to(device)
        target_full = grouped["target_full"].to(device)
        flattened = target_grouped.reshape(-1, 14)
        pairs = {}
        for k in config["condition_counts"]:
            point_visible = visible_points(flattened, views, int(k)).reshape(groups, slots)
            visible_groups = point_visible.any(-1)
            hidden_groups = ~visible_groups
            visible_points_full = flattened[point_visible.reshape(-1), :3]
            partial, _ = fps(visible_points_full, 2048)
            normalization_center = partial.mean(0)
            normalization_radius = torch.linalg.vector_norm(
                partial - normalization_center, dim=-1
            ).amax().clamp_min(1e-5)
            normalized = (partial - normalization_center) / normalization_radius
            proposal_dense = adapointr(normalized[None])[-1][0]
            proposal_dense = proposal_dense * normalization_radius + normalization_center
            proposals, _ = fps(proposal_dense, candidate_count)

            visible_centers_all = centers[visible_groups]
            visible_radii_all = radii[visible_groups]
            visible_features_all = local_features[visible_groups]
            context_centers, context_indices = fps(visible_centers_all, visible_context_count)
            context_radii = visible_radii_all[context_indices]
            context_features = visible_features_all[context_indices]
            visible_distance = nearest_distance(proposals, visible_centers_all)
            nearest_visible = torch.cdist(proposals, visible_centers_all).argmin(-1)
            proposal_radii = visible_radii_all[nearest_visible].clamp(0.005, 0.45)
            known_free = known_free_mask(
                proposals, visible_points_full, views, int(k),
                tolerance=float(config["free_space_depth_tolerance"]),
            )
            # Proposals that merely reproduce observed surfaces are not
            # completion candidates; they receive zero existence.
            allowed = (~known_free) & (
                visible_distance > float(config["proposal_visible_margin"])
            )
            hidden_centers = centers[hidden_groups]
            hidden_radii = radii[hidden_groups]
            assigned_centers, existence, target_index = greedy_assignment(
                proposals, hidden_centers, allowed
            )
            assigned_radii = proposal_radii.clone()
            positive = target_index >= 0
            if bool(positive.any()):
                assigned_radii[positive] = hidden_radii[target_index[positive]]
            pairs[str(k)] = {
                "visible_local_features": context_features.cpu().pin_memory(),
                "visible_centers": context_centers.cpu().pin_memory(),
                "visible_radii": context_radii.cpu().pin_memory(),
                "all_visible_centers": visible_centers_all.cpu().pin_memory(),
                "all_visible_grouped": target_grouped[visible_groups].cpu().pin_memory(),
                "proposals": proposals.cpu().pin_memory(),
                "proposal_radii": proposal_radii.cpu().pin_memory(),
                "known_free": known_free.cpu().pin_memory(),
                "visible_distance": visible_distance.cpu().pin_memory(),
                "target_centers": assigned_centers.cpu().pin_memory(),
                "target_radii": assigned_radii.cpu().pin_memory(),
                "existence": existence.cpu().pin_memory(),
                "hidden_centers": hidden_centers.cpu().pin_memory(),
                "hidden_radii": hidden_radii.cpu().pin_memory(),
                "target_full": target_full.cpu().pin_memory(),
                "target_grouped": target_grouped.cpu().pin_memory(),
            }
        cache[record["sequence_name"]] = pairs
        if (record_index + 1) % 10 == 0 or record_index + 1 == len(records):
            print(
                f"[cache {record_index+1}/{len(records)}] "
                f"elapsed={time.perf_counter()-cache_started:.1f}s", flush=True,
            )

    cached_names = set(cache)
    input_record_names = {row["sequence_name"] for row in records}
    train_records = [
        row for row in train_records
        if row["sequence_name"] not in input_record_names
        or row["sequence_name"] in cached_names
    ]
    val_records = [
        row for row in val_records
        if row["sequence_name"] not in input_record_names
        or row["sequence_name"] in cached_names
    ]
    foreground_audit.update({
        "train_runtime_excluded": [
            row for row in runtime_excluded if row["split"] == "train"
        ],
        "validation_runtime_excluded": [
            row for row in runtime_excluded if row["split"] == "validation"
        ],
        "train_valid_after_load": len(train_records),
        "validation_valid_after_load": len(val_records),
    })
    (args.output / "official_foreground_mask_audit.json").write_text(
        json.dumps(foreground_audit, indent=2) + "\n"
    )
    (args.output / "effective_protocol_records.json").write_text(json.dumps({
        "train": [row["sequence_name"] for row in train_records],
        "validation": [row["sequence_name"] for row in val_records],
        "runtime_excluded": runtime_excluded,
        "test_split_accessed": False,
    }, indent=2) + "\n")
    print(
        f"[active-fg-audit] train_valid={len(train_records)} "
        f"validation_valid={len(val_records)} "
        f"runtime_excluded={len(runtime_excluded)} fallback=disabled",
        flush=True,
    )
    if not val_records:
        raise RuntimeError("no valid internal-validation scenes after active foreground audit")
    if not train_records and not args.visualize_checkpoint:
        raise RuntimeError("no valid training scenes after active foreground audit")

    # AdaPoinTr is no longer needed after proposal caching.
    del adapointr
    torch.cuda.empty_cache()

    local_decoder = TeacherMaskedLocalSurfaceCompletion(
        model_dim=128, slots_per_group=slots, heads=8, depth=4
    ).to(device).eval().requires_grad_(False)
    local_state = torch.load(
        args.local_decoder_checkpoint, map_location="cpu", weights_only=False
    )["model"]
    local_decoder.load_state_dict(local_state, strict=True)

    model = SurfaceTokenRectifiedFlow(
        model_dim=int(config["model_dim"]),
        heads=int(config["heads"]), depth=int(config["depth"]),
    ).to(device)
    if args.initialize:
        initial_state = torch.load(args.initialize, map_location="cpu", weights_only=False)
        model.load_state_dict(initial_state["model"], strict=True)
        print(f"[warm-start] checkpoint={args.initialize}", flush=True)
    if args.visualize_checkpoint:
        visual_state = torch.load(
            args.visualize_checkpoint, map_location="cpu", weights_only=False
        )
        model.load_state_dict(visual_state["model"], strict=True)
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), amsgrad=True,
    )
    maximum_steps = int(config["maximum_steps"])
    warmup = int(config["warmup_steps"])
    minimum_ratio = float(config["minimum_learning_rate"]) / float(config["learning_rate"])

    def lr_factor(step):
        if step < warmup:
            return max(1e-3, (step + 1) / max(warmup, 1))
        progress = min(1.0, (step - warmup) / max(maximum_steps - warmup, 1))
        return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)

    def move(row):
        return {
            key: value.to(device, non_blocking=True)
            for key, value in row.items()
        }

    def training_loss(row, k):
        sample = move(row)
        proposals = sample["proposals"][None]
        proposal_radii = sample["proposal_radii"][None]
        target_centers = sample["target_centers"][None]
        target_radii = sample["target_radii"][None]
        exists = sample["existence"][None]
        time_value = torch.rand(1, device=device).clamp(0.02, 0.98)
        x0 = proposals + float(config["flow_noise_scale"]) * torch.randn_like(proposals)
        x1 = target_centers
        noisy = (1 - time_value[:, None, None]) * x0 + time_value[:, None, None] * x1
        target_velocity = x1 - x0
        output = model(
            sample["visible_local_features"][None],
            sample["visible_centers"][None], sample["visible_radii"][None],
            proposals, proposal_radii, sample["known_free"][None],
            sample["visible_distance"][None], noisy, time_value, k,
        )
        positive = exists > 0.5
        negative = ~positive
        flow_positive = (
            (output["velocity"] - target_velocity).square().sum(-1)[positive].mean()
            if bool(positive.any()) else output["velocity"].sum() * 0
        )
        flow_negative = (
            (output["velocity"] - target_velocity).square().sum(-1)[negative].mean()
            if bool(negative.any()) else output["velocity"].sum() * 0
        )
        positive_count = exists.sum().clamp_min(1)
        negative_count = (1 - exists).sum().clamp_min(1)
        positive_weight = (negative_count / positive_count).clamp(1.0, 20.0)
        existence_loss = F.binary_cross_entropy_with_logits(
            output["existence_logits"], exists,
            pos_weight=positive_weight,
        )
        predicted_radius = proposal_radii * torch.exp(output["log_radius_residual"])
        radius_loss = (
            (torch.log(predicted_radius.clamp_min(1e-5)) - torch.log(target_radii.clamp_min(1e-5))).abs()[positive[..., None]].mean()
            if bool(positive.any()) else predicted_radius.sum() * 0
        )
        estimated = noisy + (1 - time_value[:, None, None]) * output["velocity"]
        probability = torch.sigmoid(output["existence_logits"])[0]
        hidden = sample["hidden_centers"]
        distance = torch.cdist(estimated[0], hidden)
        precision = (distance.min(-1).values * probability).sum() / probability.sum().clamp_min(1)
        # Differentiable coverage: candidates with low existence pay an
        # additive cost and therefore cannot cheaply explain hidden targets.
        coverage = (distance + 0.10 * (1 - probability)[:, None]).min(0).values.mean()
        free_penalty = (probability * sample["known_free"].float()).mean()
        count_loss = torch.abs(probability.sum() - exists.sum()) / len(probability)
        pair = torch.cdist(estimated[0], estimated[0])
        eye = torch.eye(len(pair), device=device, dtype=torch.bool)
        weight = probability[:, None] * probability[None]
        duplicate = (
            F.relu(0.015 - pair)[~eye] * weight[~eye]
        ).sum() / weight[~eye].sum().clamp_min(1)
        loss = (
            float(config["flow_weight"]) * (flow_positive + 0.10 * flow_negative)
            + float(config["existence_weight"]) * existence_loss
            + float(config["radius_weight"]) * radius_loss
            + float(config["set_precision_weight"]) * precision
            + float(config["set_coverage_weight"]) * coverage
            + float(config["free_space_weight"]) * free_penalty
            + float(config["count_weight"]) * count_loss
            + float(config["duplicate_weight"]) * duplicate
        )
        metrics = {
            "flow": float(flow_positive.detach()),
            "existence_bce": float(existence_loss.detach()),
            "radius": float(radius_loss.detach()),
            "precision": float(precision.detach()),
            "coverage": float(coverage.detach()),
            "free": float(free_penalty.detach()),
            "predicted_count": float(probability.sum().detach()),
            "target_count": float(exists.sum()),
        }
        return loss, metrics

    @torch.no_grad()
    def validate(step):
        model.eval()
        rows = []
        for record_index, record in enumerate(val_records):
            for k in config["condition_counts"]:
                sample = move(cache[record["sequence_name"]][str(k)])
                generator = torch.Generator(device=device)
                generator.manual_seed(seed + record_index * 97 + int(k) * 1009)
                generated = model.sample(
                    sample["visible_local_features"][None],
                    sample["visible_centers"][None], sample["visible_radii"][None],
                    sample["proposals"][None], sample["proposal_radii"][None],
                    sample["known_free"][None], sample["visible_distance"][None],
                    k, steps=int(config["validation_flow_steps"]),
                    noise_scale=float(config["flow_noise_scale"]), generator=generator,
                )
                accepted = generated["existence"][0] >= float(config["existence_threshold"])
                if not bool(accepted.any()):
                    accepted[torch.argmax(generated["existence"][0])] = True
                predicted_missing = generated["centers"][0, accepted]
                complete_prediction = torch.cat(
                    (sample["all_visible_centers"], predicted_missing), dim=0
                )
                proposal_accepted = (
                    (~sample["known_free"])
                    & (sample["visible_distance"] > float(config["proposal_visible_margin"]))
                )
                proposal_missing = sample["proposals"][proposal_accepted]
                geometry = set_metrics(
                    complete_prediction, sample["target_grouped"][:, 0, :3],
                    sample["all_visible_centers"], sample["hidden_centers"],
                )
                proposal_geometry = set_metrics(
                    torch.cat((sample["all_visible_centers"], proposal_missing), dim=0),
                    sample["target_grouped"][:, 0, :3], sample["all_visible_centers"],
                    sample["hidden_centers"],
                )
                render_metrics = {}
                if record_index < int(config["render_validation_scenes"]):
                    candidate_count_now = int(accepted.sum())
                    visible_features = sample["visible_local_features"]
                    visible_centers = sample["visible_centers"]
                    visible_radii = sample["visible_radii"]
                    zero_features = torch.zeros(
                        candidate_count_now, slots, 14, device=device
                    )
                    decoder_features = torch.cat((visible_features, zero_features), dim=0)[None]
                    decoder_centers = torch.cat(
                        (visible_centers, predicted_missing), dim=0
                    )[None]
                    decoder_radii = torch.cat(
                        (visible_radii, generated["radii"][0, accepted]), dim=0
                    )[None]
                    decoder_visible = torch.cat((
                        torch.ones(len(visible_centers), device=device, dtype=torch.bool),
                        torch.zeros(candidate_count_now, device=device, dtype=torch.bool),
                    ))[None]
                    decoded = local_decoder(
                        decoder_features, decoder_centers, decoder_radii,
                        decoder_visible, k,
                    )
                    unified = combine_visible_generated(
                        sample["all_visible_grouped"], decoded, accepted=torch.ones(
                            candidate_count_now, device=device, dtype=torch.bool
                        ), candidate_offset=len(visible_centers),
                    )
                    visible_only = prediction_from_grouped(sample["all_visible_grouped"])
                    _, base_render = render_loss(
                        visible_only, sample["target_full"], config
                    )
                    _, completed_render = render_loss(
                        unified, sample["target_full"], config
                    )
                    render_metrics = {
                        f"visible_{name}": value for name, value in base_render.items()
                    }
                    render_metrics.update({
                        f"completed_{name}": value for name, value in completed_render.items()
                    })
                    if args.visualize_checkpoint:
                        teacher_render, visible_render = rasterize(
                            visible_only, sample["target_full"], int(config["render_size"])
                        )
                        _, completion_render = rasterize(
                            unified, sample["target_full"], int(config["render_size"])
                        )
                        panel_metrics = {**render_metrics}
                        filename = f"{record['sequence_name']}_K{k}.png"
                        save_render_panel(
                            args.visual_output / filename,
                            teacher_render, visible_render, completion_render,
                            record["sequence_name"], int(k), panel_metrics,
                        )
                row = {
                    "step": step, "scene": record["sequence_name"], "K": int(k),
                    "accepted_count": int(accepted.sum()),
                    "target_hidden_count": int(len(sample["hidden_centers"])),
                    "known_free_candidate_count": int(sample["known_free"].sum()),
                    "known_free_candidate_fraction": float(sample["known_free"].float().mean()),
                    "free_space_fraction": float(sample["known_free"][accepted].float().mean()) if bool(accepted.any()) else 0.0,
                    **geometry,
                    **{f"proposal_{name}": value for name, value in proposal_geometry.items()},
                    **render_metrics,
                }
                rows.append(row)
            print(
                f"[val {record_index+1}/{len(val_records)}] "
                f"scene={record['sequence_name']}", flush=True,
            )
        aggregate = {}
        for k in config["condition_counts"]:
            subset = [row for row in rows if row["K"] == int(k)]
            numeric = [
                key for key, value in subset[0].items()
                if isinstance(value, (int, float)) and key not in ("step", "K")
            ]
            aggregate[str(k)] = {
                key: float(np.mean([row[key] for row in subset if key in row]))
                for key in numeric if all(key in row for row in subset)
            }
        score = float(np.mean([
            value["hidden_coverage_mean"] + value["hidden_precision_mean"]
            + (1 - value["hidden_fscore_005"])
            for value in aggregate.values()
        ]))
        model.train()
        print(f"[validation-summary] step={step} score={score:.6f} by_k={json.dumps(aggregate)}", flush=True)
        return score, aggregate, rows

    if args.visualize_checkpoint:
        checkpoint = torch.load(
            args.visualize_checkpoint, map_location="cpu", weights_only=False
        )
        score, aggregate, rows = validate(int(checkpoint.get("step", 0)))
        args.visual_output.mkdir(parents=True, exist_ok=True)
        (args.visual_output / "manifest.json").write_text(json.dumps({
            "checkpoint": str(args.visualize_checkpoint),
            "scenes": args.visual_scenes,
            "score": score,
            "aggregate": aggregate,
            "rows": rows,
            "test_split_accessed": False,
        }, indent=2) + "\n")
        print(f"[visual-complete] output={args.visual_output}", flush=True)
        return

    trace = []
    best_score = float("inf")
    best_payload = None
    bad = 0
    started = time.perf_counter()
    model.train()
    for step in range(1, maximum_steps + 1):
        record = train_records[(step - 1) % len(train_records)]
        k = int(random.choice((1, 1, 2, 2, 4, 8)))
        loss, metrics = training_loss(cache[record["sequence_name"]][str(k)], k)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip"])
        )
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"non-finite gradient at step {step}")
        optimizer.step(); scheduler.step()
        event = {
            "step": step, "scene": record["sequence_name"], "K": k,
            "loss": float(loss.detach()), "grad_norm": float(gradient),
            "lr": float(optimizer.param_groups[0]["lr"]), **metrics,
        }
        trace.append(event)
        if step == 1 or step % 25 == 0:
            print(
                f"[train {step}/{maximum_steps}] scene={record['sequence_name']} K={k} "
                f"loss={event['loss']:.4f} flow={event['flow']:.4f} "
                f"cov={event['coverage']:.4f} count={event['predicted_count']:.1f}/"
                f"{event['target_count']:.0f} grad={event['grad_norm']:.2f}", flush=True,
            )
        if step % int(config["checkpoint_every"]) == 0:
            torch.save({
                "step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "config": config,
            }, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        if step % int(config["validation_every"]) == 0 or step == maximum_steps:
            score, aggregate, rows = validate(step)
            payload = {"step": step, "score": score, "aggregate": aggregate}
            if score < best_score - float(config["early_stop_min_delta"]):
                best_score, best_payload, bad = score, payload, 0
                torch.save({
                    "step": step, "model": model.state_dict(), "config": config,
                    "score": score, "aggregate": aggregate,
                }, args.output / "best.pt")
            else:
                bad += 1
            (args.output / "validation_latest.json").write_text(json.dumps({
                **payload, "rows": rows, "test_split_accessed": False,
            }, indent=2) + "\n")
            if step >= int(config["minimum_steps"]) and bad >= int(config["early_stop_patience"]):
                print(f"[early-stop] step={step} bad={bad}", flush=True)
                break

    final_step = trace[-1]["step"]
    score, aggregate, rows = validate(final_step)
    torch.save({
        "step": final_step, "model": model.state_dict(), "config": config,
        "score": score, "aggregate": aggregate,
    }, args.output / "last.pt")
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    (args.output / "paired_validation.json").write_text(json.dumps({
        "protocol": "teacher_surface_token_rectified_flow_n1_v1",
        "rows": rows, "aggregate": aggregate,
        "test_split_accessed": False, "test_used_for_tuning": False,
    }, indent=2) + "\n")
    summary = {
        "stage": config["stage_name"], "completed": True, "steps": final_step,
        "train_scenes": len(train_records), "validation_scenes": len(val_records),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "best": best_payload, "final_score": score, "aggregate": aggregate,
        "elapsed_seconds": time.perf_counter() - started,
        "cache_seconds": started - cache_started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "adapointr_frozen": True, "local_decoder_frozen": True,
        "oracle_hidden_centres_at_inference": False,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
