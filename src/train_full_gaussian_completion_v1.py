#!/usr/bin/env python3
"""Stage-B smoke and Stage-C overfit runner for unified full Gaussian v1.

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
from full_gaussian_completion_v1 import (
    UnifiedFullGaussianModel, build_visible_sim3_frame,
    canonicalise_gaussians, canonicalise_camera_extrinsics,
    gaussian_evidence_features, bounded_visible_residual_loss,
    weighted_surface_chamfer,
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
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--query-count", type=int, default=128)
    parser.add_argument("--visible-count", type=int, default=384)
    parser.add_argument("--hidden-count", type=int, default=1536)
    parser.add_argument("--render-long-side", type=int, default=96)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--checkpoint-every", type=int, default=250)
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
def prepare_case(prior, vggt, adapter, record, case_config, args, device, dtype, index):
    k_values = (1, 2, 4, 8)
    k = k_values[index % len(k_values)]
    sample = adapter.load_sample(
        record, step=2_100_000 + index, condition_count=k,
        target_count=max(2, int(case_config.get("target_views", 2))),
        policy="distributed" if index % 2 == 0 else "clustered",
    )
    if not sample.get("teacher_gaussian_available", False):
        return None
    prediction, _ = legacy.forward_real_k(vggt, sample["input"], device, dtype)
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

    target_dataset_extrinsics, target_intrinsics = legacy.dataset_cameras(
        sample["target_views"], source_hw
    )
    target_extrinsics = canonicalise_camera_extrinsics(
        target_dataset_extrinsics[None].to(device), teacher_frame
    )[0]
    target_intrinsics = target_intrinsics.to(device)
    alignment = {"mode": "shared_visible_sim3"}
    input_fraction = torch.full_like(confidence[None], k / 8.0)
    evidence = gaussian_evidence_features(
        visible, confidence[None], foreground_selected[None],
        input_fraction, input_fraction,
    )
    payload = {
        "scene": record["sequence_name"], "K": k,
        "visible": {key: _cpu(value) for key, value in visible.items()},
        "evidence": _cpu(evidence), "hidden_xyz": _cpu(hidden_xyz[None]),
        "frame": {
            "world_to_reference": _cpu(frame.world_to_reference),
            "reference_to_world": _cpu(frame.reference_to_world),
            "centre": _cpu(frame.centre), "radius": _cpu(frame.radius),
        },
        "target_extrinsics": _cpu(target_extrinsics),
        "target_intrinsics": _cpu(target_intrinsics),
        "target_gt": _cpu(sample["target_gt"]),
        "target_mask": _cpu(sample["target_mask"]),
        "target_valid": _cpu(sample["target_valid"]),
        "source_hw": source_hw,
        "alignment": alignment,
    }
    return payload


def move_case(case, device):
    result = dict(case)
    result["visible"] = {key: value.to(device) for key, value in case["visible"].items()}
    for key in ("evidence", "hidden_xyz", "target_extrinsics", "target_intrinsics",
                "target_gt", "target_mask", "target_valid"):
        result[key] = case[key].to(device)
    frame_data = {key: value.to(device) for key, value in case["frame"].items()}
    from full_gaussian_completion_v1 import VisibleSim3Frame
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
    loss = full_l1 + object_l1 + 0.25 * leakage + 2.0 * contribution
    return loss, {
        "render_full_l1": float(full_l1.detach()),
        "render_object_l1": float(object_l1.detach()),
        "completion_object_alpha": float(completion_object_alpha.detach()),
        "completion_leakage": float(leakage.detach()),
        "render_alpha_mean": float(alpha.mean().detach()),
    }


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
    records = [train_by_name[name] for name in selected["train"]][:args.train_scenes]
    adapter = legacy.UCO3DRealKAdapter(
        args.uco3d_root, records, load_teacher_gaussians=True,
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
    del vggt, prior, adapter
    torch.cuda.empty_cache()

    hidden_dim = 96 if args.smoke else 160
    depth = 2 if args.smoke else 4
    model = UnifiedFullGaussianModel(
        query_count=args.query_count, hidden_dim=hidden_dim, heads=8, depth=depth
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    trace_path = args.output / "train_trace.jsonl"
    peak = 0
    last_metrics = None
    for step in range(1, args.steps + 1):
        case = move_case(prepared[(step - 1) % len(prepared)], device)
        model.train(); optimizer.zero_grad(set_to_none=True)
        prediction = model(case["visible"], case["evidence"], hard_split=False)
        geometry = weighted_surface_chamfer(prediction, case["hidden_xyz"])
        visible_guard = bounded_visible_residual_loss(prediction, case["visible"])
        render, render_metrics = render_loss(prediction, case, step, args.render_long_side)
        activity = prediction["activity"].mean()
        activity_floor = F.relu(activity.new_tensor(0.03) - activity)
        loss = geometry + 0.75 * render + 3.0 * visible_guard + 2.0 * activity_floor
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
            "completion_opacity_mean": float(prediction["opacity"][:, count:].mean().detach()),
            "gradient_norm": float(gradient_norm), **render_metrics,
        }
        with trace_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(last_metrics) + "\n")
        if step <= 4 or step % 25 == 0:
            print(json.dumps({"event": "train", **last_metrics}), flush=True)
        if step % args.checkpoint_every == 0:
            torch.save({"step": step, "model": model.state_dict(), "optimizer": optimizer.state_dict()}, args.output / f"step_{step:06d}.pt")
    torch.save({"step": args.steps, "model": model.state_dict()}, args.output / "last.pt")
    summary = {
        "completed": True, "stage": "B_smoke" if args.smoke else "C_overfit40",
        "train_scenes": len(prepared), "steps": args.steps,
        "query_count": args.query_count,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_gib": peak / 2**30, "prepare_seconds": time.time() - start,
        "last": last_metrics, "blind_test_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"event": "complete", **summary}), flush=True)


if __name__ == "__main__":
    main()
