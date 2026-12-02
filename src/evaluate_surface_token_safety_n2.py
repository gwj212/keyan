#!/usr/bin/env python3
"""N2 safety controller for the accepted sparse-view N1 generator.

K=1/2 are deliberately bit-identical to N1 selection.  For K=4/8, a small
cardinality model predicts how many generated surface charts are still needed,
then selects only the highest-confidence candidates that remain inside every
observed silhouette and behind the observed depth surface.  The N1 flow and
the accepted local Gaussian decoder remain frozen.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import types

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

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
from train_teacher_surface_token_flow import (
    combine_visible_generated,
    known_free_mask,
    nearest_distance,
    prediction_from_grouped,
    set_metrics,
)
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--adapointr-checkpoint", type=Path, required=True)
    parser.add_argument("--flow-checkpoint", type=Path, required=True)
    parser.add_argument("--local-decoder-checkpoint", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--gate-checkpoint", type=Path)
    parser.add_argument("--balance-audit", action="store_true")
    parser.add_argument("--train-quality-ranker", action="store_true")
    parser.add_argument("--quality-ranker-checkpoint", type=Path)
    parser.add_argument("--visual-output", type=Path)
    parser.add_argument("--full-train-protocol", action="store_true")
    return parser.parse_args()


class CardinalityGate(nn.Module):
    def __init__(self, feature_dim=18, width=96):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, width), nn.GELU(), nn.LayerNorm(width),
            nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1),
        )

    def forward(self, value):
        return self.network(value)[..., 0]


class CandidateQualityRanker(nn.Module):
    """Deployable DeepSets ranker for choosing useful completion centres."""

    def __init__(self, feature_dim, width=128):
        super().__init__()
        self.embed = nn.Sequential(
            nn.Linear(feature_dim, width), nn.GELU(), nn.LayerNorm(width),
            nn.Linear(width, width), nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(width * 3, width), nn.GELU(), nn.LayerNorm(width),
            nn.Linear(width, 1),
        )

    def forward(self, value, valid=None):
        hidden = self.embed(value)
        if valid is None:
            valid = torch.ones(hidden.shape[:-1], device=hidden.device, dtype=torch.bool)
        weight = valid.to(hidden.dtype)[..., None]
        mean = (hidden * weight).sum(-2) / weight.sum(-2).clamp_min(1.0)
        masked = hidden.masked_fill(~valid[..., None], -1e4)
        maximum = masked.amax(-2)
        context = torch.cat((mean, maximum), dim=-1)[..., None, :].expand(
            *hidden.shape[:-1], mean.shape[-1] * 2
        )
        return self.head(torch.cat((hidden, context), dim=-1))[..., 0]


@torch.no_grad()
def silhouette_free_mask(
    candidates, observed, viewmats, k, tolerance=0.02,
    size=128, cell=4, dilation=1,
):
    """Reject final centres visible in front of, or outside, input silhouettes."""
    grid = (size + cell - 1) // cell
    focal = 0.8 * size
    rejected = torch.zeros(len(candidates), device=candidates.device, dtype=torch.bool)
    for view in viewmats[:k]:
        obs_camera = observed @ view[:3, :3].T + view[:3, 3]
        obs_depth = obs_camera[:, 2]
        obs_x = torch.floor((focal * obs_camera[:, 0] / obs_depth.clamp_min(1e-6) + size / 2) / cell).long()
        obs_y = torch.floor((focal * obs_camera[:, 1] / obs_depth.clamp_min(1e-6) + size / 2) / cell).long()
        obs_valid = (obs_depth > 0.01) & (obs_x >= 0) & (obs_x < grid) & (obs_y >= 0) & (obs_y < grid)
        obs_index = obs_y[obs_valid] * grid + obs_x[obs_valid]
        zbuffer = torch.full((grid * grid,), float("inf"), device=candidates.device)
        zbuffer.scatter_reduce_(0, obs_index, obs_depth[obs_valid], reduce="amin", include_self=True)
        occupied = torch.zeros(grid * grid, device=candidates.device)
        occupied.scatter_(0, obs_index, 1.0)
        occupied = occupied.view(1, 1, grid, grid)
        if dilation:
            kernel = 2 * int(dilation) + 1
            occupied = F.max_pool2d(occupied, kernel, stride=1, padding=int(dilation))
        occupied = occupied.flatten() > 0

        camera = candidates @ view[:3, :3].T + view[:3, 3]
        depth = camera[:, 2]
        x = torch.floor((focal * camera[:, 0] / depth.clamp_min(1e-6) + size / 2) / cell).long()
        y = torch.floor((focal * camera[:, 1] / depth.clamp_min(1e-6) + size / 2) / cell).long()
        valid = (depth > 0.01) & (x >= 0) & (x < grid) & (y >= 0) & (y < grid)
        index = (y * grid + x).clamp(0, grid * grid - 1)
        outside_silhouette = valid & (~occupied[index])
        in_front = valid & torch.isfinite(zbuffer[index]) & (depth < zbuffer[index] - tolerance)
        rejected |= outside_silhouette | in_front | (~valid)
    return rejected


def gate_features(sample, generated, groups, candidate_count):
    probability = generated["existence"][0]
    visible = sample["all_visible_centers"]
    extent = visible.amax(0) - visible.amin(0)
    radii = sample["visible_radii"][:, 0]
    quantiles = torch.quantile(probability, torch.tensor(
        [0.10, 0.25, 0.50, 0.75, 0.90], device=probability.device
    ))
    # nearest_distance includes self; use pairwise second neighbour for density.
    pair = torch.cdist(visible, visible)
    pair.fill_diagonal_(float("inf"))
    spacing = pair.min(-1).values
    k = float(sample["K"])
    return torch.cat((
        torch.tensor([
            k / 8.0,
            len(visible) / groups,
            float((probability >= 0.5).float().mean()),
            float(probability.mean()), float(probability.std()),
        ], device=probability.device),
        quantiles,
        extent,
        torch.tensor([
            float(radii.mean()), float(radii.std()),
            float(spacing.mean()), float(spacing.std()),
            min(len(sample["observed_points"]), groups * 8) / (groups * 8),
        ], device=probability.device),
    ))


def quality_features(sample, generated, dynamic_free, groups, candidate_count):
    """Per-candidate features available from inputs and frozen N1 predictions only."""
    centers = generated["centers"][0]
    proposals = sample["proposals"]
    visible = sample["all_visible_centers"]
    center = visible.mean(0)
    scale = torch.linalg.vector_norm(visible.amax(0) - visible.amin(0)).clamp_min(1e-4)
    nearest_visible = torch.cdist(centers, visible).min(-1).values
    probability = generated["existence"][0]
    global_feature = gate_features(sample, generated, groups, candidate_count)
    local = torch.cat((
        (centers - center) / scale,
        (proposals - center) / scale,
        (centers - proposals) / scale,
        generated["radii"][0] / scale,
        sample["proposal_radii"] / scale,
        sample["visible_distance"][:, None] / scale,
        nearest_visible[:, None] / scale,
        probability[:, None],
        torch.tanh(generated["existence_logits"][0])[:, None],
        dynamic_free[:, None].to(centers.dtype),
        torch.linalg.vector_norm(centers - center, dim=-1, keepdim=True) / scale,
    ), dim=-1)
    return torch.cat((
        local,
        global_feature[None].expand(len(local), -1),
    ), dim=-1)


def save_policy_panel(path, scene, k, metrics, renders):
    """Save real 3D renders for Teacher, visible, N1, N2, ranker and oracle."""
    from PIL import Image, ImageDraw

    names = ["Teacher", "Visible-only", "N1", "N2", "N2.3 ranker", "Oracle"]
    size = renders["teacher"][0].shape[1]
    left, header = 58, 72
    canvas = Image.new("RGB", (left + len(names) * size, header + 12 * size), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), f"scene={scene} K={k} | genuine 3D renders; no GT compositing", fill="black")
    draw.text(
        (6, 25),
        "RGB-L1 N1/N2/rank/oracle="
        f"{metrics['n1_render_render_rgb_object']:.4f}/"
        f"{metrics['n2_render_render_rgb_object']:.4f}/"
        f"{metrics['ranked_render_render_rgb_object']:.4f}/"
        f"{metrics['oracle_render_render_rgb_object']:.4f}",
        fill="black",
    )
    draw.text(
        (6, 45),
        "soft-IoU N1/N2/rank/oracle="
        f"{metrics['n1_render_soft_alpha_iou']:.4f}/"
        f"{metrics['n2_render_soft_alpha_iou']:.4f}/"
        f"{metrics['ranked_render_soft_alpha_iou']:.4f}/"
        f"{metrics['oracle_render_soft_alpha_iou']:.4f}",
        fill="black",
    )
    for column, name in enumerate(names):
        draw.text((left + column * size + 3, header - 16), name, fill="black")

    def rgb_image(value):
        array = (value.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="RGB")

    def alpha_image(value):
        array = (value.detach().cpu()[..., 0].clamp(0, 1) * 255).round().to(torch.uint8).numpy()
        return Image.fromarray(array, mode="L").convert("RGB")

    keys = ["teacher", "visible", "n1", "n2", "ranked", "oracle"]
    for view in range(6):
        draw.text((4, header + view * size + 4), f"rgb {view}", fill="black")
        draw.text((4, header + (view + 6) * size + 4), f"alpha {view}", fill="black")
        for column, key in enumerate(keys):
            rgb, alpha = renders[key]
            canvas.paste(rgb_image(rgb[view]), (left + column * size, header + view * size))
            canvas.paste(alpha_image(alpha[view]), (left + column * size, header + (view + 6) * size))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke_only:
        config["gate_steps"] = 10
        config["ranker_steps"] = 10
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
    record_seed_index = {
        record["sequence_name"]: index
        for index, record in enumerate(train_records + val_records)
    }
    needs_training_records = bool(args.train_quality_ranker and not args.quality_ranker_checkpoint)
    records = (
        train_records + val_records
        if (not args.gate_checkpoint) or needs_training_records
        else val_records
    )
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

    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils.") or name == "models":
            del sys.modules[name]
    sys.path.insert(0, str(args.pointr_root))
    pointr_utils = types.ModuleType("utils")
    pointr_utils.__path__ = [str(args.pointr_root / "utils")]
    pointr_utils.__package__ = "utils"
    sys.modules["utils"] = pointr_utils
    old_cwd = Path.cwd(); os.chdir(args.pointr_root)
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
    groups = int(config["groups"]); slots = int(config["slots_per_group"])
    candidate_count = int(config["candidate_count"])
    context_count = int(config["visible_context_count"])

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
            visible_points_full = flattened[point_visible.reshape(-1), :3]
            partial, _ = fps(visible_points_full, 2048)
            center = partial.mean(0)
            radius = torch.linalg.vector_norm(partial - center, dim=-1).amax().clamp_min(1e-5)
            dense = adapointr(((partial - center) / radius)[None])[-1][0] * radius + center
            proposals, _ = fps(dense, candidate_count)
            visible_centers_all = centers[visible_groups]
            visible_radii_all = radii[visible_groups]
            visible_features_all = local_features[visible_groups]
            context_centers, context_indices = fps(visible_centers_all, context_count)
            nearest_visible = torch.cdist(proposals, visible_centers_all).argmin(-1)
            pairs[str(k)] = {
                "K": int(k),
                "visible_local_features": visible_features_all[context_indices].cpu(),
                "visible_centers": context_centers.cpu(),
                "visible_radii": visible_radii_all[context_indices].cpu(),
                "all_visible_centers": visible_centers_all.cpu(),
                "all_visible_grouped": target_grouped[visible_groups].cpu(),
                "observed_points": visible_points_full.cpu(),
                "proposals": proposals.cpu(),
                "proposal_radii": visible_radii_all[nearest_visible].clamp(0.005, 0.45).cpu(),
                "known_free": known_free_mask(
                    proposals, visible_points_full, views, int(k),
                    tolerance=float(config["free_space_depth_tolerance"]),
                ).cpu(),
                "visible_distance": nearest_distance(proposals, visible_centers_all).cpu(),
                "hidden_centers": centers[~visible_groups].cpu(),
                "target_grouped": target_grouped.cpu(),
                "target_full": target_full.cpu(),
            }
        cache[record["sequence_name"]] = pairs
        if (record_index + 1) % 10 == 0 or record_index + 1 == len(records):
            print(f"[cache {record_index+1}/{len(records)}] elapsed={time.perf_counter()-cache_started:.1f}s", flush=True)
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
    records = [row for row in records if row["sequence_name"] in cached_names]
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
    if ((not args.gate_checkpoint) or needs_training_records) and not train_records:
        raise RuntimeError("no valid training scenes after active foreground audit")
    del adapointr; torch.cuda.empty_cache()

    flow_state = torch.load(args.flow_checkpoint, map_location="cpu", weights_only=False)
    flow = SurfaceTokenRectifiedFlow(
        model_dim=int(config["model_dim"]), heads=int(config["heads"]), depth=int(config["depth"]),
    ).to(device).eval().requires_grad_(False)
    flow.load_state_dict(flow_state["model"], strict=True)
    local_decoder = TeacherMaskedLocalSurfaceCompletion(
        model_dim=128, slots_per_group=slots, heads=8, depth=4,
    ).to(device).eval().requires_grad_(False)
    local_decoder.load_state_dict(torch.load(
        args.local_decoder_checkpoint, map_location="cpu", weights_only=False
    )["model"], strict=True)

    def move(row):
        return {key: value.to(device) if torch.is_tensor(value) else value for key, value in row.items()}

    generated_cache = {}
    feature_rows, targets = [], []
    with torch.no_grad():
        for record_index, record in enumerate(records):
            generated_cache[record["sequence_name"]] = {}
            for k in config["condition_counts"]:
                sample = move(cache[record["sequence_name"]][str(k)])
                generator = torch.Generator(device=device)
                global_index = record_seed_index[record["sequence_name"]]
                generator.manual_seed(int(config["seed"]) + global_index * 97 + int(k) * 1009)
                generated = flow.sample(
                    sample["visible_local_features"][None], sample["visible_centers"][None],
                    sample["visible_radii"][None], sample["proposals"][None],
                    sample["proposal_radii"][None], sample["known_free"][None],
                    sample["visible_distance"][None], int(k),
                    steps=int(config["validation_flow_steps"]),
                    noise_scale=float(config["flow_noise_scale"]), generator=generator,
                )
                generated_cache[record["sequence_name"]][str(k)] = {
                    name: value.detach().cpu() for name, value in generated.items()
                }
                if (not args.gate_checkpoint) and record in train_records:
                    feature_rows.append(gate_features(sample, generated, groups, candidate_count).cpu())
                    targets.append(min(len(sample["hidden_centers"]), candidate_count) / candidate_count)
            if (record_index + 1) % 20 == 0 or record_index + 1 == len(records):
                print(f"[flow-cache {record_index+1}/{len(records)}]", flush=True)

    trace = []
    if args.gate_checkpoint:
        gate_payload = torch.load(args.gate_checkpoint, map_location="cpu", weights_only=False)
        mean = gate_payload["feature_mean"].to(device)
        std = gate_payload["feature_std"].to(device)
        gate = CardinalityGate(feature_dim=len(mean), width=int(config["gate_width"])).to(device)
        gate.load_state_dict(gate_payload["model"], strict=True)
        gate.eval().requires_grad_(False)
        print(f"[gate-load] {args.gate_checkpoint}", flush=True)
    else:
        feature_rows = torch.stack(feature_rows).to(device)
        targets = torch.tensor(targets, device=device, dtype=torch.float32)
        mean = feature_rows.mean(0); std = feature_rows.std(0).clamp_min(1e-4)
        normalized = (feature_rows - mean) / std
        gate = CardinalityGate(feature_dim=feature_rows.shape[-1], width=int(config["gate_width"])).to(device)
        optimizer = torch.optim.AdamW(gate.parameters(), lr=float(config["gate_learning_rate"]), weight_decay=1e-4)
        random.seed(int(config["seed"])); torch.manual_seed(int(config["seed"])); torch.cuda.manual_seed_all(int(config["seed"]))
        for step in range(1, int(config["gate_steps"]) + 1):
            index = torch.randint(0, len(normalized), (min(int(config["gate_batch_size"]), len(normalized)),), device=device)
            prediction = torch.sigmoid(gate(normalized[index]))
            loss = F.smooth_l1_loss(prediction, targets[index], beta=0.05)
            optimizer.zero_grad(set_to_none=True); loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(gate.parameters(), 1.0)
            optimizer.step()
            if step == 1 or step % 100 == 0:
                event = {"step": step, "loss": float(loss), "grad": float(gradient)}
                trace.append(event)
                print(f"[gate {step}/{config['gate_steps']}] loss={event['loss']:.6f} grad={event['grad']:.3f}", flush=True)

    quality_trace = []
    quality_training = []
    ranker = None
    if args.train_quality_ranker or args.quality_ranker_checkpoint:
        # Build labels only from training scenes.  Validation scenes remain
        # completely untouched until the final fixed-policy evaluation below.
        if args.quality_ranker_checkpoint:
            payload = torch.load(args.quality_ranker_checkpoint, map_location="cpu", weights_only=False)
            quality_mean = payload["feature_mean"].to(device)
            quality_std = payload["feature_std"].to(device)
            ranker = CandidateQualityRanker(
                len(quality_mean), width=int(config["ranker_width"])
            ).to(device)
            ranker.load_state_dict(payload["model"], strict=True)
            ranker.eval().requires_grad_(False)
            print(f"[ranker-load] {args.quality_ranker_checkpoint}", flush=True)
        else:
            for record in train_records:
                for k in config["condition_counts"]:
                    if int(k) <= int(config["preserve_through_k"]):
                        continue
                    sample = move(cache[record["sequence_name"]][str(k)])
                    generated = {
                        name: value.to(device)
                        for name, value in generated_cache[record["sequence_name"]][str(k)].items()
                    }
                    dynamic_free = silhouette_free_mask(
                        generated["centers"][0], sample["observed_points"], views, int(k),
                        tolerance=float(config["free_space_depth_tolerance"]),
                        dilation=int(config["silhouette_dilation"]),
                    )
                    safe = (
                        (~dynamic_free)
                        & (sample["visible_distance"] > float(config["proposal_visible_margin"]))
                        & (generated["existence"][0] >= float(config["existence_floor"]))
                    )
                    if len(sample["hidden_centers"]):
                        distance = torch.cdist(
                            generated["centers"][0], sample["hidden_centers"]
                        ).min(-1).values
                    else:
                        distance = torch.full(
                            (candidate_count,), 1.0, device=device,
                            dtype=generated["centers"].dtype,
                        )
                    quality_training.append((
                        quality_features(
                            sample, generated, dynamic_free, groups, candidate_count
                        ).cpu(),
                        distance.cpu(), safe.cpu(),
                    ))
            stacked = torch.cat([row[0] for row in quality_training], dim=0)
            quality_mean = stacked.mean(0).to(device)
            quality_std = stacked.std(0).clamp_min(1e-4).to(device)
            del stacked
            ranker = CandidateQualityRanker(
                len(quality_mean), width=int(config["ranker_width"])
            ).to(device)
            optimizer = torch.optim.AdamW(
                ranker.parameters(), lr=float(config["ranker_learning_rate"]),
                weight_decay=float(config.get("ranker_weight_decay", 1e-4)),
            )
            ranker.train()
            random.seed(int(config["seed"]) + 17)
            torch.manual_seed(int(config["seed"]) + 17)
            for step in range(1, int(config["ranker_steps"]) + 1):
                batch_index = torch.randint(
                    0, len(quality_training),
                    (min(int(config["ranker_batch_size"]), len(quality_training)),),
                )
                feature = torch.stack([quality_training[int(i)][0] for i in batch_index]).to(device)
                distance = torch.stack([quality_training[int(i)][1] for i in batch_index]).to(device)
                valid = torch.stack([quality_training[int(i)][2] for i in batch_index]).to(device)
                score = ranker((feature - quality_mean) / quality_std, valid)
                losses = []
                for batch_row in range(len(feature)):
                    use = valid[batch_row]
                    if int(use.sum()) < 2:
                        continue
                    d = distance[batch_row, use]
                    s = score[batch_row, use]
                    target_quality = torch.exp(
                        -d / float(config["ranker_distance_scale"])
                    )
                    regression = F.smooth_l1_loss(
                        torch.sigmoid(s), target_quality, beta=0.1
                    )
                    target_distribution = torch.softmax(
                        -d / float(config["ranker_temperature"]), dim=0
                    )
                    listwise = -(target_distribution * F.log_softmax(s, dim=0)).sum()
                    positive = (d <= float(config["ranker_positive_distance"])).to(s.dtype)
                    positive_count = positive.sum().clamp_min(1.0)
                    negative_count = (1.0 - positive).sum().clamp_min(1.0)
                    weight = torch.where(
                        positive > 0,
                        (negative_count / positive_count).clamp(max=12.0),
                        torch.ones_like(positive),
                    )
                    classification = F.binary_cross_entropy_with_logits(
                        s, positive, weight=weight
                    )
                    losses.append(
                        regression
                        + float(config["ranker_listwise_weight"]) * listwise
                        + float(config["ranker_classification_weight"]) * classification
                    )
                loss = torch.stack(losses).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                gradient = torch.nn.utils.clip_grad_norm_(ranker.parameters(), 1.0)
                optimizer.step()
                if step == 1 or step % 100 == 0:
                    event = {"step": step, "loss": float(loss), "grad": float(gradient)}
                    quality_trace.append(event)
                    print(
                        f"[ranker {step}/{config['ranker_steps']}] "
                        f"loss={event['loss']:.6f} grad={event['grad']:.3f}",
                        flush=True,
                    )
            ranker.eval().requires_grad_(False)
            torch.save({
                "model": ranker.state_dict(),
                "feature_mean": quality_mean.cpu(),
                "feature_std": quality_std.cpu(),
                "config": config,
            }, args.output / "candidate_quality_ranker.pt")

    rows = []
    for record_index, record in enumerate(val_records):
        for k in config["condition_counts"]:
            sample = move(cache[record["sequence_name"]][str(k)])
            generated = {name: value.to(device) for name, value in generated_cache[record["sequence_name"]][str(k)].items()}
            probability = generated["existence"][0]
            n1 = probability >= float(config["existence_threshold"])
            if not bool(n1.any()): n1[torch.argmax(probability)] = True
            dynamic_free = silhouette_free_mask(
                generated["centers"][0], sample["observed_points"], views, int(k),
                tolerance=float(config["free_space_depth_tolerance"]),
                dilation=int(config["silhouette_dilation"]),
            )
            if int(k) <= int(config["preserve_through_k"]):
                n2 = n1.clone()
                predicted_count = int(n2.sum())
            else:
                feature = gate_features(sample, generated, groups, candidate_count)
                predicted_fraction = torch.sigmoid(gate(((feature - mean) / std)[None]))[0]
                predicted_count = int(torch.round(predicted_fraction * candidate_count).clamp(0, candidate_count))
                safe = (
                    (~dynamic_free)
                    & (sample["visible_distance"] > float(config["proposal_visible_margin"]))
                    & (probability >= float(config["existence_floor"]))
                )
                safe_index = torch.nonzero(safe, as_tuple=False)[:, 0]
                n2 = torch.zeros_like(n1)
                if predicted_count > 0 and len(safe_index):
                    keep = safe_index[torch.topk(probability[safe_index], min(predicted_count, len(safe_index))).indices]
                    n2[keep] = True

            prune = n1 & (~dynamic_free)
            replace = prune.clone()
            desired = int(n1.sum())
            replacement_pool = torch.nonzero(
                (~dynamic_free)
                & (~replace)
                & (sample["visible_distance"] > float(config["proposal_visible_margin"])),
                as_tuple=False,
            )[:, 0]
            needed = max(0, desired - int(replace.sum()))
            if needed and len(replacement_pool):
                refill = replacement_pool[
                    torch.topk(probability[replacement_pool], min(needed, len(replacement_pool))).indices
                ]
                replace[refill] = True
            # The low-K audit selected pruning: it improves topology/alpha while
            # changing RGB by less than 7e-5, and avoids synthetic refills.
            balanced = prune if int(k) <= int(config["preserve_through_k"]) else n2
            ranked = balanced.clone()
            if ranker is not None and int(k) > int(config["preserve_through_k"]):
                safe = (
                    (~dynamic_free)
                    & (sample["visible_distance"] > float(config["proposal_visible_margin"]))
                    & (probability >= float(config["existence_floor"]))
                )
                feature = quality_features(
                    sample, generated, dynamic_free, groups, candidate_count
                )
                with torch.no_grad():
                    quality_score = ranker(
                        ((feature - quality_mean) / quality_std)[None], safe[None]
                    )[0]
                safe_index = torch.nonzero(safe, as_tuple=False)[:, 0]
                ranked = torch.zeros_like(n1)
                if predicted_count > 0 and len(safe_index):
                    keep = safe_index[
                        torch.topk(
                            quality_score[safe_index],
                            min(predicted_count, len(safe_index)),
                        ).indices
                    ]
                    ranked[keep] = True
            oracle = n2.clone()
            if args.balance_audit and int(k) > int(config["preserve_through_k"]):
                safe = (
                    (~dynamic_free)
                    & (sample["visible_distance"] > float(config["proposal_visible_margin"]))
                )
                safe_index = torch.nonzero(safe, as_tuple=False)[:, 0]
                oracle = torch.zeros_like(n1)
                if predicted_count > 0 and len(safe_index) and len(sample["hidden_centers"]):
                    oracle_distance = torch.cdist(
                        generated["centers"][0, safe_index], sample["hidden_centers"]
                    ).min(-1).values
                    keep = safe_index[
                        torch.topk(
                            oracle_distance, min(predicted_count, len(safe_index)), largest=False
                        ).indices
                    ]
                    oracle[keep] = True

            def evaluate(mask):
                missing = generated["centers"][0, mask]
                complete = torch.cat((sample["all_visible_centers"], missing), dim=0)
                geometry = set_metrics(
                    complete, sample["target_grouped"][:, 0, :3],
                    sample["all_visible_centers"], sample["hidden_centers"],
                )
                count_now = int(mask.sum())
                zero_features = torch.zeros(count_now, slots, 14, device=device)
                decoder_features = torch.cat((sample["visible_local_features"], zero_features), dim=0)[None]
                decoder_centers = torch.cat((sample["visible_centers"], missing), dim=0)[None]
                decoder_radii = torch.cat((sample["visible_radii"], generated["radii"][0, mask]), dim=0)[None]
                decoder_visible = torch.cat((
                    torch.ones(len(sample["visible_centers"]), device=device, dtype=torch.bool),
                    torch.zeros(count_now, device=device, dtype=torch.bool),
                ))[None]
                decoded = local_decoder(decoder_features, decoder_centers, decoder_radii, decoder_visible, int(k))
                unified = combine_visible_generated(
                    sample["all_visible_grouped"], decoded,
                    accepted=torch.ones(count_now, device=device, dtype=torch.bool),
                    candidate_offset=len(sample["visible_centers"]),
                )
                _, render = render_loss(unified, sample["target_full"], config)
                return geometry, render, unified

            n1_geometry, n1_render, n1_unified = evaluate(n1)
            n2_geometry, n2_render, n2_unified = evaluate(n2)
            if args.balance_audit:
                prune_geometry, prune_render, prune_unified = evaluate(prune)
                replace_geometry, replace_render, replace_unified = evaluate(replace)
                balanced_geometry, balanced_render, balanced_unified = evaluate(balanced)
                oracle_geometry, oracle_render, oracle_unified = evaluate(oracle)
            if ranker is not None:
                ranked_geometry, ranked_render, ranked_unified = evaluate(ranked)
                zero_from = int(config.get("zero_completion_from_k", 999))
                final = torch.zeros_like(ranked) if int(k) >= zero_from else ranked
                final_geometry, final_render, final_unified = evaluate(final)
            visible_only = prediction_from_grouped(sample["all_visible_grouped"])
            _, visible_render = render_loss(visible_only, sample["target_full"], config)
            row = {
                "scene": record["sequence_name"], "K": int(k),
                "target_hidden_count": int(len(sample["hidden_centers"])),
                "n1_count": int(n1.sum()), "n2_count": int(n2.sum()),
                "predicted_count": predicted_count,
                "dynamic_free_count": int(dynamic_free.sum()),
                **{f"visible_{name}": value for name, value in visible_render.items()},
                **{f"n1_{name}": value for name, value in n1_geometry.items()},
                **{f"n1_render_{name}": value for name, value in n1_render.items()},
                **{f"n2_{name}": value for name, value in n2_geometry.items()},
                **{f"n2_render_{name}": value for name, value in n2_render.items()},
            }
            if args.balance_audit:
                row.update({
                    "prune_count": int(prune.sum()), "replace_count": int(replace.sum()),
                    "balanced_count": int(balanced.sum()),
                    "oracle_count": int(oracle.sum()),
                    **{f"prune_{name}": value for name, value in prune_geometry.items()},
                    **{f"prune_render_{name}": value for name, value in prune_render.items()},
                    **{f"replace_{name}": value for name, value in replace_geometry.items()},
                    **{f"replace_render_{name}": value for name, value in replace_render.items()},
                    **{f"balanced_{name}": value for name, value in balanced_geometry.items()},
                    **{f"balanced_render_{name}": value for name, value in balanced_render.items()},
                    **{f"oracle_{name}": value for name, value in oracle_geometry.items()},
                    **{f"oracle_render_{name}": value for name, value in oracle_render.items()},
                })
            if ranker is not None:
                row.update({
                    "ranked_count": int(ranked.sum()),
                    **{f"ranked_{name}": value for name, value in ranked_geometry.items()},
                    **{f"ranked_render_{name}": value for name, value in ranked_render.items()},
                    "final_count": int(final.sum()),
                    **{f"final_{name}": value for name, value in final_geometry.items()},
                    **{f"final_render_{name}": value for name, value in final_render.items()},
                })
            if args.visual_output and ranker is not None and args.balance_audit:
                teacher_pair, visible_pair = rasterize(
                    visible_only, sample["target_full"], int(config["render_size"])
                )
                _, n1_pair = rasterize(
                    n1_unified, sample["target_full"], int(config["render_size"])
                )
                _, n2_pair = rasterize(
                    n2_unified, sample["target_full"], int(config["render_size"])
                )
                _, ranked_pair = rasterize(
                    ranked_unified, sample["target_full"], int(config["render_size"])
                )
                _, oracle_pair = rasterize(
                    oracle_unified, sample["target_full"], int(config["render_size"])
                )
                save_policy_panel(
                    args.visual_output / f"{record['sequence_name']}_K{k}.png",
                    record["sequence_name"], int(k), row,
                    {
                        "teacher": teacher_pair,
                        "visible": visible_pair,
                        "n1": n1_pair,
                        "n2": n2_pair,
                        "ranked": ranked_pair,
                        "oracle": oracle_pair,
                    },
                )
            rows.append(row)
        print(f"[val {record_index+1}/{len(val_records)}] scene={record['sequence_name']}", flush=True)

    aggregate = {}
    for k in config["condition_counts"]:
        subset = [row for row in rows if row["K"] == int(k)]
        numeric = [key for key, value in subset[0].items() if key not in ("scene", "K") and isinstance(value, (int, float))]
        aggregate[str(k)] = {key: float(np.mean([row[key] for row in subset])) for key in numeric}
    if not args.gate_checkpoint:
        torch.save({
            "model": gate.state_dict(), "feature_mean": mean.cpu(), "feature_std": std.cpu(),
            "config": config,
        }, args.output / "cardinality_gate.pt")
    (args.output / "train_trace.json").write_text(json.dumps({
        "cardinality_gate": trace,
        "quality_ranker": quality_trace,
    }, indent=2) + "\n")
    (args.output / "paired_validation.json").write_text(json.dumps({
        "rows": rows, "aggregate": aggregate, "test_split_accessed": False,
    }, indent=2) + "\n")
    summary = {
        "completed": True, "train_scenes": len(train_records), "validation_scenes": len(val_records),
        "flow_checkpoint": str(args.flow_checkpoint), "flow_frozen": True,
        "local_decoder_frozen": True,
        "low_k_n2_preserved_by_construction": True,
        "low_k_balanced_policy": "final-centre-prune" if args.balance_audit else "n1",
        "balance_audit": bool(args.balance_audit),
        "gate_parameter_count": sum(p.numel() for p in gate.parameters()),
        "quality_ranker_parameter_count": (
            sum(p.numel() for p in ranker.parameters()) if ranker is not None else 0
        ),
        "final_policy": (
            f"K<=2 prune; 2<K<{int(config.get('zero_completion_from_k', 999))} rank; "
            f"K>={int(config.get('zero_completion_from_k', 999))} zero-completion"
            if ranker is not None else "not-evaluated"
        ),
        "aggregate": aggregate, "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[complete] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
