#!/usr/bin/env python3
"""Stage-B/D/E runner for unified full Gaussian completion v2.

The old bridge is used only as a read-only data/model loader.  The trainable
representation is ``UnifiedFullGaussianModel`` and Teacher Gaussians are labels
only.  Inference inputs remain RGB-derived VGGT evidence.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [
    str(PROJECT), str(PROJECT / "src"), str(PROJECT / "vendor" / "uco3d"),
    str(PROJECT / "vendor"), "/root/vggt", "/root/genvggt360/vendor",
]

import train_adapointr_vggt_gaussian_bridge as legacy
from full_gaussian_completion_v2 import (
    UnifiedFullGaussianModel, build_visible_sim3_frame,
    canonicalise_gaussians, canonicalise_camera_extrinsics,
    gaussian_evidence_features, bounded_visible_residual_loss,
    surface_geometry_losses, load_teacher_n1_initialization,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case-config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--adapointr-checkpoint", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-scenes", type=int, default=2)
    parser.add_argument("--validation-scenes", type=int, default=0)
    parser.add_argument("--record-source", choices=("selected", "protocol"), default="selected")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--query-count", type=int, default=128)
    parser.add_argument("--visible-count", type=int, default=384)
    parser.add_argument("--hidden-count", type=int, default=1536)
    parser.add_argument("--render-long-side", type=int, default=96)
    parser.add_argument("--storage-long-side", type=int, default=160)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoint-every", type=int, default=250)
    parser.add_argument("--teacher-n1-checkpoint", type=Path)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--validate-every", type=int, default=0)
    parser.add_argument("--validation-render-cases", type=int, default=30)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def _cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    return value


def _select_visible(base, foreground_probability, valid_masks, k, count):
    valid = valid_masks[:k].reshape(-1).to(foreground_probability.device) > 0.5
    foreground = foreground_probability[:k].reshape(-1)[valid]
    opacity = base["opacity"][:, 0].float().clamp(0, 1)
    finite = torch.isfinite(base["xyz"]).all(dim=1)
    finite &= torch.isfinite(base["scale"]).all(dim=1)
    score = foreground.float() * opacity
    candidates = torch.nonzero(finite & (opacity > 0.02), as_tuple=False)[:, 0]
    if len(candidates) < 32:
        raise ValueError("fewer than 32 finite visible Gaussians")
    threshold = torch.quantile(score[candidates], 0.80)
    selected = candidates[(score[candidates] >= threshold) & (foreground[candidates] > 0.05)]
    if len(selected) < 32:
        selected = candidates[torch.topk(score[candidates], min(32, len(candidates))).indices]
    selected = legacy.deterministic_spatial_sample(
        base["xyz"].float(), selected, min(count, len(selected))
    )
    if len(selected) < count:
        selected = selected.repeat((count + len(selected) - 1) // len(selected))[:count]
    confidence = score[selected, None].clamp(1e-4, 1.0)
    return selected, confidence, foreground[selected, None].clamp(0, 1)


@torch.no_grad()
def prepare_case(
    prior, vggt, adapter, record, case_config, args, device, dtype, index,
    k_override=None,
):
    k_values = (1, 2, 3, 4, 6, 8)
    k = int(k_override if k_override is not None else k_values[index % len(k_values)])
    sample = adapter.load_sample(
        record, step=2_100_000 + index, condition_count=k,
        target_count=max(2, int(case_config.get("target_views", 2))),
        policy="distributed" if index % 2 == 0 else "clustered",
    )
    if not sample.get("teacher_gaussian_available", False):
        return None
    prediction, tokens = legacy.forward_real_k(vggt, sample["input"], device, dtype)
    foreground = legacy.predicted_foreground_probability(prediction, sample["valid"], k)
    base = legacy.scene_gaussians(prediction, sample["valid"])
    selected, confidence, foreground_selected = _select_visible(
        base, foreground, sample["valid"], k, args.visible_count
    )
    source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    condition_extrinsics, _, bottom = legacy.prepare_cameras(
        prediction, source_hw, source_hw=source_hw
    )
    world_to_first = torch.cat((condition_extrinsics[:1], bottom[None]), dim=1)
    selected_world = {key: base[key][selected].float()[None] for key in (
        "xyz", "scale", "rotation", "opacity", "color"
    )}
    frame = build_visible_sim3_frame(
        selected_world["xyz"], world_to_first,
        selected_world["opacity"], confidence[None],
    )
    visible = canonicalise_gaussians(selected_world, frame)
    image_evidence, _, projection_fraction = legacy.project_patch_features(
        prediction, tokens[:, :k], selected_world["xyz"][0], source_hw
    )

    teacher = sample["teacher_object_gaussians"]
    condition_visibility, _ = legacy.projected_visibility(
        teacher, sample["condition_uco3d_cameras"],
        int(case_config["teacher_visibility_size"]), device,
    )
    active = legacy.active_teacher_indices(teacher, device)
    teacher_visible = active & condition_visibility.any(dim=0)
    teacher_visible_index = torch.nonzero(
        teacher_visible, as_tuple=False
    )[:, 0]
    teacher_visible_index = legacy.deterministic_spatial_sample(
        teacher.means.to(device), teacher_visible_index,
        max(args.visible_count, 256),
    )
    if len(teacher_visible_index) < 32:
        return None
    hidden = active & ~condition_visibility.any(dim=0)
    hidden_index = torch.nonzero(hidden, as_tuple=False)[:, 0]
    hidden_index = legacy.deterministic_spatial_sample(
        teacher.means.to(device), hidden_index, args.hidden_count
    )
    if len(hidden_index) < 32:
        return None

    # Teacher and VGGT each build the same canonical contract from only the
    # surfaces visible in the selected K inputs.  They share the first-input
    # camera axes, a weighted visible centre and a p95 visible radius; no old
    # bridge similarity is allowed to leak into the full-shape target.
    condition_dataset_extrinsics, _ = legacy.dataset_cameras(
        sample["condition_views"][:1], source_hw
    )
    first_dataset_extrinsic = condition_dataset_extrinsics[:1].to(device)
    dataset_bottom = first_dataset_extrinsic.new_tensor(
        [[[0.0, 0.0, 0.0, 1.0]]]
    )
    teacher_world_to_first = torch.cat(
        (first_dataset_extrinsic, dataset_bottom), dim=1
    )
    visible_teacher_cpu = teacher_visible_index.to(teacher.means.device)
    teacher_visible_xyz = teacher.means[visible_teacher_cpu].to(device).float()[None]
    teacher_visible_opacity = torch.sigmoid(
        teacher.opacities[visible_teacher_cpu].to(device).float()
    ).reshape(1, -1, 1)
    teacher_frame = build_visible_sim3_frame(
        teacher_visible_xyz, teacher_world_to_first, teacher_visible_opacity
    )
    hidden_cpu = hidden_index.to(teacher.means.device)
    hidden_native_xyz = teacher.means[hidden_cpu].to(device).float()[None]
    hidden_xyz = teacher_frame.canonicalise_xyz(hidden_native_xyz)[0]

    condition_dataset_extrinsics, condition_intrinsics = legacy.dataset_cameras(
        sample["condition_views"], source_hw
    )
    condition_extrinsics = canonicalise_camera_extrinsics(
        condition_dataset_extrinsics[None].to(device), teacher_frame
    )[0]
    target_dataset_extrinsics, target_intrinsics = legacy.dataset_cameras(
        sample["target_views"], source_hw
    )
    target_extrinsics = canonicalise_camera_extrinsics(
        target_dataset_extrinsics[None].to(device), teacher_frame
    )[0]
    condition_intrinsics = condition_intrinsics.to(device)
    target_intrinsics = target_intrinsics.to(device)
    storage_hw = proportional_hw(source_hw, args.storage_long_side)
    condition_intrinsics = legacy.scale_intrinsics(
        condition_intrinsics, storage_hw, source_hw=source_hw
    )
    target_intrinsics = legacy.scale_intrinsics(
        target_intrinsics, storage_hw, source_hw=source_hw
    )

    def resized(value, mode):
        if value.ndim == 3:
            value = value[:, None]
            result = F.interpolate(value.float(), storage_hw, mode=mode)
            return result[:, 0]
        kwargs = {"align_corners": False} if mode != "nearest" else {}
        if mode != "nearest":
            kwargs["antialias"] = True
        return F.interpolate(value.float(), storage_hw, mode=mode, **kwargs)
    alignment = {"mode": "shared_visible_sim3"}
    input_fraction = torch.full_like(confidence[None], k / 8.0)
    evidence = gaussian_evidence_features(
        visible, confidence[None], foreground_selected[None],
        input_fraction, input_fraction,
    )
    payload = {
        "scene": record["sequence_name"], "K": k,
        "visible": {key: _cpu(value) for key, value in visible.items()},
        "evidence": _cpu(evidence),
        "image_evidence": _cpu(image_evidence[None].half()),
        "projection_fraction": float(projection_fraction.mean()),
        "hidden_xyz": _cpu(hidden_xyz[None]),
        "frame": {
            "world_to_reference": _cpu(frame.world_to_reference),
            "reference_to_world": _cpu(frame.reference_to_world),
            "centre": _cpu(frame.centre), "radius": _cpu(frame.radius),
        },
        "condition_extrinsics": _cpu(condition_extrinsics),
        "condition_intrinsics": _cpu(condition_intrinsics),
        "condition_gt": _cpu(resized(sample["condition_gt"], "bilinear").half()),
        "condition_mask": _cpu(resized(sample["condition_mask"], "nearest") > 0.5),
        "condition_valid": _cpu(resized(sample["valid"], "nearest") > 0.5),
        "target_extrinsics": _cpu(target_extrinsics),
        "target_intrinsics": _cpu(target_intrinsics),
        "target_gt": _cpu(resized(sample["target_gt"], "bilinear").half()),
        "target_mask": _cpu(resized(sample["target_mask"], "nearest") > 0.5),
        "target_valid": _cpu(resized(sample["target_valid"], "nearest") > 0.5),
        "source_hw": storage_hw,
        "alignment": alignment,
    }
    return payload


def move_case(case, device):
    result = dict(case)
    result["visible"] = {key: value.to(device) for key, value in case["visible"].items()}
    for key in (
        "evidence", "image_evidence", "hidden_xyz",
        "condition_extrinsics", "condition_intrinsics", "condition_gt",
        "condition_mask", "condition_valid", "target_extrinsics",
        "target_intrinsics", "target_gt", "target_mask", "target_valid",
    ):
        result[key] = case[key].to(device)
    frame_data = {key: value.to(device) for key, value in case["frame"].items()}
    from full_gaussian_completion_v2 import VisibleSim3Frame
    result["frame"] = VisibleSim3Frame(**frame_data)
    return result


def proportional_hw(source_hw, long_side):
    height, width = source_hw
    scale = long_side / max(height, width)
    return max(32, round(height * scale)), max(32, round(width * scale))


def render_loss(prediction, case, step, render_long_side):
    # Target cameras were converted to the same first-input canonical frame as
    # the Teacher labels, so render the unified prediction directly in that
    # frame.  This avoids reintroducing the rejected legacy camera Sim(3).
    world = {
        key: prediction[key][0]
        for key in ("xyz", "scale", "rotation", "opacity", "color")
    }
    slot = step % len(case["target_extrinsics"])
    render_hw = proportional_hw(case["source_hw"], render_long_side)
    intrinsic = legacy.scale_intrinsics(
        case["target_intrinsics"], render_hw, source_hw=case["source_hw"]
    )[slot]
    bottom = case["target_extrinsics"].new_tensor([[0.0, 0.0, 0.0, 1.0]])
    target = F.interpolate(
        case["target_gt"][slot:slot+1], render_hw,
        mode="bilinear", align_corners=False, antialias=True,
    )[0]
    mask = F.interpolate(
        case["target_mask"][slot:slot+1, None].float(), render_hw, mode="nearest"
    )[0, 0]
    valid = F.interpolate(
        case["target_valid"][slot:slot+1, None].float(), render_hw, mode="nearest"
    )[0, 0]
    rgb, alpha = legacy.rasterize(
        world, case["target_extrinsics"][slot], intrinsic, bottom, render_hw
    )
    pixels = valid.sum().clamp_min(1.0)
    full_l1 = ((rgb - target).abs().mean(0) * valid).sum() / pixels
    object_pixels = (mask * valid).sum().clamp_min(1.0)
    object_l1 = ((rgb - target).abs().mean(0) * mask * valid).sum() / object_pixels
    count = int(prediction["visible_count"])
    completion = {key: value[count:] for key, value in world.items()}
    _, completion_alpha = legacy.rasterize(
        completion, case["target_extrinsics"][slot], intrinsic, bottom, render_hw
    )
    completion_object_alpha = (completion_alpha * mask * valid).sum() / object_pixels
    leakage_pixels = ((1.0 - mask) * valid).sum().clamp_min(1.0)
    leakage = (completion_alpha * (1.0 - mask) * valid).sum() / leakage_pixels
    contribution = F.relu(completion_alpha.new_tensor(0.01) - completion_object_alpha)
    intersection = (alpha * mask * valid).sum()
    silhouette_dice = 1.0 - (2.0 * intersection + 1.0) / (
        (alpha * valid).sum() + (mask * valid).sum() + 1.0
    )

    # Protect one actual input view on every step.  This is a direct deployment
    # constraint: completion must not purchase novel-view gains by corrupting
    # the K observed views.
    condition_slot = step % len(case["condition_extrinsics"])
    condition_intrinsic = legacy.scale_intrinsics(
        case["condition_intrinsics"], render_hw, source_hw=case["source_hw"]
    )[condition_slot]
    condition_target = F.interpolate(
        case["condition_gt"][condition_slot:condition_slot+1].float(), render_hw,
        mode="bilinear", align_corners=False, antialias=True,
    )[0]
    condition_mask = F.interpolate(
        case["condition_mask"][condition_slot:condition_slot+1, None].float(),
        render_hw, mode="nearest",
    )[0, 0]
    condition_valid = F.interpolate(
        case["condition_valid"][condition_slot:condition_slot+1, None].float(),
        render_hw, mode="nearest",
    )[0, 0]
    condition_rgb, _ = legacy.rasterize(
        world, case["condition_extrinsics"][condition_slot], condition_intrinsic,
        bottom, render_hw,
    )
    condition_pixels = condition_valid.sum().clamp_min(1.0)
    condition_object_pixels = (condition_mask * condition_valid).sum().clamp_min(1.0)
    condition_full_l1 = (
        (condition_rgb - condition_target).abs().mean(0) * condition_valid
    ).sum() / condition_pixels
    condition_object_l1 = (
        (condition_rgb - condition_target).abs().mean(0)
        * condition_mask * condition_valid
    ).sum() / condition_object_pixels
    loss = (
        full_l1 + object_l1 + 0.50 * silhouette_dice + 0.50 * leakage
        + 2.0 * contribution + condition_full_l1 + condition_object_l1
    )
    return loss, {
        "render_full_l1": float(full_l1.detach()),
        "render_object_l1": float(object_l1.detach()),
        "completion_object_alpha": float(completion_object_alpha.detach()),
        "completion_leakage": float(leakage.detach()),
        "silhouette_dice_loss": float(silhouette_dice.detach()),
        "condition_full_l1": float(condition_full_l1.detach()),
        "condition_object_l1": float(condition_object_l1.detach()),
        "render_alpha_mean": float(alpha.mean().detach()),
    }


def _masked_psnr(rgb, target, weight):
    pixels = weight.sum().clamp_min(1.0)
    mse = (((rgb - target).float().square().mean(0)) * weight).sum() / pixels
    return float((-10.0 * torch.log10(mse.clamp_min(1e-8))).detach())


@torch.no_grad()
def evaluate_case(model, cpu_case, device, render_long_side):
    case = move_case(cpu_case, device)
    model.eval()
    prediction = model(
        case["visible"], case["evidence"], case["image_evidence"], hard_split=True
    )
    visible_count = int(prediction["visible_count"])
    opacity = prediction["opacity"][0, visible_count:, 0]
    xyz = prediction["xyz"][0, visible_count:]
    active = opacity > 0.02
    if not bool(active.any()):
        active[opacity.argmax()] = True
    active_xyz = xyz[active].float()
    target_xyz = case["hidden_xyz"][0].float()
    distance = torch.cdist(active_xyz, target_xyz)
    precision_distance = distance.amin(dim=1)
    coverage_distance = distance.amin(dim=0)
    precision_hit = (precision_distance < 0.05).float().mean()
    coverage_hit = (coverage_distance < 0.05).float().mean()
    fscore = 2.0 * precision_hit * coverage_hit / (
        precision_hit + coverage_hit
    ).clamp_min(1e-6)
    metrics = {
        "scene": case["scene"], "K": int(case["K"]),
        "hidden_precision": float(precision_distance.mean()),
        "hidden_coverage": float(coverage_distance.mean()),
        "hidden_coverage_p95": float(torch.quantile(coverage_distance, 0.95)),
        "fscore_005": float(fscore),
        "active_gaussians": int(active.sum()),
        "effective_fraction": float((opacity > 0.05).float().mean()),
        "mean_completion_opacity": float(opacity.mean()),
        "image_gate": float(prediction["image_gate"]),
    }
    world = {
        key: prediction[key][0]
        for key in ("xyz", "scale", "rotation", "opacity", "color")
    }
    baseline = {key: value[:visible_count] for key, value in world.items()}
    completion = {key: value[visible_count:] for key, value in world.items()}
    bottom = prediction["xyz"].new_tensor([[0.0, 0.0, 0.0, 1.0]])
    render_hw = proportional_hw(case["source_hw"], render_long_side)

    def render_group(prefix):
        extrinsics = case[f"{prefix}_extrinsics"]
        intrinsics = legacy.scale_intrinsics(
            case[f"{prefix}_intrinsics"], render_hw,
            source_hw=case["source_hw"],
        )
        gt = F.interpolate(
            case[f"{prefix}_gt"].float(), render_hw, mode="bilinear",
            align_corners=False, antialias=True,
        )
        mask = F.interpolate(
            case[f"{prefix}_mask"][:, None].float(), render_hw, mode="nearest"
        )[:, 0]
        valid = F.interpolate(
            case[f"{prefix}_valid"][:, None].float(), render_hw, mode="nearest"
        )[:, 0]
        indices = sorted(set((0, len(extrinsics) - 1)))
        full_delta, object_delta, alpha_object, leakage = [], [], [], []
        for slot in indices:
            rgb, _ = legacy.rasterize(
                world, extrinsics[slot], intrinsics[slot], bottom, render_hw
            )
            base_rgb, _ = legacy.rasterize(
                baseline, extrinsics[slot], intrinsics[slot], bottom, render_hw
            )
            _, completion_alpha = legacy.rasterize(
                completion, extrinsics[slot], intrinsics[slot], bottom, render_hw
            )
            object_weight = mask[slot] * valid[slot]
            full_delta.append(
                _masked_psnr(rgb, gt[slot], valid[slot])
                - _masked_psnr(base_rgb, gt[slot], valid[slot])
            )
            object_delta.append(
                _masked_psnr(rgb, gt[slot], object_weight)
                - _masked_psnr(base_rgb, gt[slot], object_weight)
            )
            alpha_object.append(float(
                (completion_alpha * object_weight).sum()
                / object_weight.sum().clamp_min(1.0)
            ))
            background = (1.0 - mask[slot]) * valid[slot]
            leakage.append(float(
                (completion_alpha * background).sum()
                / background.sum().clamp_min(1.0)
            ))
        return {
            f"{prefix}_full_psnr_delta": float(np.mean(full_delta)),
            f"{prefix}_object_psnr_delta": float(np.mean(object_delta)),
            f"{prefix}_completion_alpha": float(np.mean(alpha_object)),
            f"{prefix}_completion_leakage": float(np.mean(leakage)),
        }

    metrics.update(render_group("target"))
    metrics.update(render_group("condition"))
    return metrics


def _median(rows, key):
    return float(np.median([row[key] for row in rows]))


@torch.no_grad()
def validate_and_gate(model, validation_cases, args, device):
    rows = []
    for index, case in enumerate(validation_cases):
        row = evaluate_case(model, case, device, args.render_long_side)
        rows.append(row)
        print(json.dumps({"event": "validation", "index": index + 1, **row}), flush=True)
    by_k = {}
    for k in (1, 2, 4, 8):
        group = [row for row in rows if row["K"] == k]
        if not group:
            continue
        by_k[str(k)] = {
            "cases": len(group),
            "hidden_coverage_median": _median(group, "hidden_coverage"),
            "hidden_coverage_p95_median": _median(group, "hidden_coverage_p95"),
            "fscore_005_median": _median(group, "fscore_005"),
            "target_object_psnr_delta_median": _median(group, "target_object_psnr_delta"),
            "target_full_psnr_delta_median": _median(group, "target_full_psnr_delta"),
            "condition_object_psnr_delta_median": _median(group, "condition_object_psnr_delta"),
            "condition_full_psnr_delta_median": _median(group, "condition_full_psnr_delta"),
            "target_completion_alpha_median": _median(group, "target_completion_alpha"),
            "target_completion_leakage_median": _median(group, "target_completion_leakage"),
            "active_gaussians_median": _median(group, "active_gaussians"),
            "effective_fraction_median": _median(group, "effective_fraction"),
        }
    required = (1, 2, 4)
    checks = {
        "all_required_k_present": all(str(k) in by_k for k in required),
        "hidden_coverage_lt_0_12": all(
            by_k.get(str(k), {}).get("hidden_coverage_median", 1.0) < 0.12
            for k in required
        ),
        "target_object_gain_ge_0_3db": all(
            by_k.get(str(k), {}).get("target_object_psnr_delta_median", -99.0) >= 0.30
            for k in required
        ),
        "input_object_degradation_le_0_10db": all(
            by_k.get(str(k), {}).get("condition_object_psnr_delta_median", -99.0) >= -0.10
            for k in required
        ),
        "effective_alpha_ge_0_05": all(
            by_k.get(str(k), {}).get("target_completion_alpha_median", 0.0) >= 0.05
            for k in required
        ),
        "completion_leakage_le_0_10": all(
            by_k.get(str(k), {}).get("target_completion_leakage_median", 1.0) <= 0.10
            for k in required
        ),
        "coverage_tail_le_0_35": all(
            by_k.get(str(k), {}).get("hidden_coverage_p95_median", 1.0) <= 0.35
            for k in required
        ),
    }
    # The strict numerical gate is necessary but the saved validation rows and
    # panels still need a qualitative topology review before publication.
    gate = {
        "all_passed": bool(all(checks.values())),
        "checks": checks, "by_k": by_k, "rows": rows,
        "threshold_source": "unified_full_gaussian_completion_handoff_20261130.md",
        "blind_test_accessed": False,
    }
    (args.output / "validation_gate.json").write_text(
        json.dumps(gate, indent=2) + "\n"
    )
    print(json.dumps({"event": "gate", **gate}, default=str), flush=True)
    return gate


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    case_config = json.loads(args.case_config.read_text())
    seed = 20261130
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device, dtype = torch.device("cuda:0"), torch.bfloat16
    print(json.dumps({"event": "start", "args": vars(args)}, default=str), flush=True)
    print(torch.cuda.get_device_name(device), flush=True)
    vggt = legacy.load_vggt(args.stage2a, device)
    # The unified full-Gaussian v1 path does not consume AdaPoinTr proposals.
    # Keep the CLI arguments for protocol compatibility, but do not instantiate
    # the legacy prior: doing so adds an unused dependency and can import the
    # wrong top-level ``utils`` package after VGGT has been loaded.
    prior = None
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = legacy.load_uco3d_protocol(args.uco3d_protocol_dir)
    train_by_name = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    validation_by_name = {
        row["sequence_name"]: row for row in protocol.get("validation_scenes", [])
    }
    if args.record_source == "protocol":
        records = list(protocol["train_scenes"][:args.train_scenes])
    else:
        records = [train_by_name[name] for name in selected["train"]][:args.train_scenes]
    validation_records = [
        validation_by_name[name] for name in selected.get("validation", [])
        if name in validation_by_name
    ]
    validation_seen = {row["sequence_name"] for row in validation_records}
    validation_records.extend(
        row for row in protocol.get("validation_scenes", [])
        if row["sequence_name"] not in validation_seen
    )
    validation_records = validation_records[:args.validation_scenes]
    adapter = legacy.UCO3DRealKAdapter(
        args.uco3d_root, records + validation_records, load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop", long_side=518,
    )
    prepared = []
    start = time.time()
    for index, record in enumerate(records):
        try:
            case = prepare_case(
                prior, vggt, adapter, record, case_config, args, device, dtype, index
            )
        except Exception as error:
            print(json.dumps({"event": "prepare_skip", "scene": record["sequence_name"], "error": repr(error)}), flush=True)
            continue
        if case is not None:
            prepared.append(case)
            print(json.dumps({"event": "prepared", "index": len(prepared), "scene": case["scene"], "K": case["K"]}), flush=True)
    if len(prepared) < min(2, args.train_scenes):
        raise RuntimeError(f"only {len(prepared)} usable cases were prepared")
    torch.save(prepared, args.output / "prepared_cases.pt")
    validation_cases = []
    for record_index, record in enumerate(validation_records):
        for k in (1, 2, 4, 8):
            try:
                case = prepare_case(
                    prior, vggt, adapter, record, case_config, args, device, dtype,
                    10_000 + record_index, k_override=k,
                )
            except Exception as error:
                print(json.dumps({
                    "event": "validation_prepare_skip",
                    "scene": record["sequence_name"], "K": k,
                    "error": repr(error),
                }), flush=True)
                continue
            if case is not None:
                validation_cases.append(case)
                print(json.dumps({
                    "event": "validation_prepared", "index": len(validation_cases),
                    "scene": case["scene"], "K": case["K"],
                }), flush=True)
    if validation_records:
        torch.save(validation_cases, args.output / "validation_cases.pt")
    del vggt, prior, adapter
    torch.cuda.empty_cache()

    hidden_dim = 96 if args.smoke else 192
    depth = 2 if args.smoke else 4
    model = UnifiedFullGaussianModel(
        query_count=args.query_count, hidden_dim=hidden_dim, heads=8, depth=depth
    ).to(device)
    if args.resume:
        payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(payload.get("model", payload), strict=True)
        print(json.dumps({"event": "resumed", "checkpoint": str(args.resume)}), flush=True)
    elif args.teacher_n1_checkpoint and not args.smoke:
        copied = load_teacher_n1_initialization(model, args.teacher_n1_checkpoint)
        print(json.dumps({
            "event": "teacher_n1_initialised", "checkpoint": str(args.teacher_n1_checkpoint),
            "copied_tensors": len(copied),
        }), flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    trace_path = args.output / "train_trace.jsonl"
    peak = 0
    last_metrics = None
    for step in range(1, args.steps + 1):
        case = move_case(prepared[(step - 1) % len(prepared)], device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        prediction = model(
            case["visible"], case["evidence"], case["image_evidence"],
            hard_split=False,
        )
        geometry, geometry_metrics = surface_geometry_losses(
            prediction, case["hidden_xyz"], case["visible"]["xyz"]
        )
        visible_guard = bounded_visible_residual_loss(prediction, case["visible"])
        render, render_metrics = render_loss(prediction, case, step, args.render_long_side)
        activity = prediction["activity"].mean()
        desired_activity = activity.new_tensor(max(0.01, 0.55 * (1.0 - case["K"] / 8.0)))
        activity_count = F.smooth_l1_loss(activity, desired_activity)
        child_scale = prediction["scale"][:, int(prediction["visible_count"]):]
        oversized = F.relu(child_scale.max(dim=-1).values - 0.08).mean()
        loss = (
            geometry + 0.75 * render + 4.0 * visible_guard
            + 1.5 * activity_count + 2.0 * oversized
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step}")
        loss.backward()
        gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
        if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise FloatingPointError(f"non-finite or missing gradients at step {step}")
        gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        peak = max(peak, torch.cuda.max_memory_allocated(device))
        count = int(prediction["visible_count"])
        last_metrics = {
            "step": step, "scene": case["scene"], "K": case["K"],
            "loss": float(loss.detach()), "geometry": float(geometry.detach()),
            "visible_guard": float(visible_guard.detach()),
            "activity_mean": float(activity.detach()),
            "desired_activity": float(desired_activity),
            "activity_count_loss": float(activity_count.detach()),
            "oversized_scale_loss": float(oversized.detach()),
            "completion_opacity_mean": float(prediction["opacity"][:, count:].mean().detach()),
            "gradient_norm": float(gradient_norm),
            **{key: float(value.detach()) for key, value in geometry_metrics.items()},
            **render_metrics,
        }
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(last_metrics) + "\n")
        if step <= 4 or step % 25 == 0:
            print(json.dumps({"event": "train", **last_metrics}), flush=True)
        if step == args.steps or (args.checkpoint_every > 0 and step % args.checkpoint_every == 0):
            latest = args.output / "last.pt"
            temporary = latest.with_suffix(".pt.tmp")
            torch.save({"step": step, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict()}, temporary)
            temporary.replace(latest)
    gate = None
    if validation_cases:
        gate = validate_and_gate(model, validation_cases, args, device)
    summary = {
        "completed": True,
        "stage": "B_smoke" if args.smoke else (
            "D_300_gate" if args.train_scenes <= 300 else "E_7700_train"
        ),
        "train_scenes": len(prepared), "steps": args.steps,
        "query_count": args.query_count,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_gib": peak / 2**30, "prepare_seconds": time.time() - start,
        "last": last_metrics,
        "validation_gate_passed": None if gate is None else gate["all_passed"],
        "blind_test_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
