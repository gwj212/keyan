#!/usr/bin/env python3
"""Train the first joint Gaussian-set gate on native rectangular uCO3D.

This experiment fixes the failure observed when independently predicted
per-view Gaussian sets are concatenated.  The frozen VGGT-G reconstruction
and the frozen Teacher-trained completion queries share one token memory with
a new view-gauge decoder.  The decoder applies bounded, zero-centred Sim(3)
residuals to every visible Gaussian before visible and missing Gaussians are
rendered together.  No blind/test manifest is read.

The first gate intentionally optimizes only the relative gauge head.  It must
show that merged input reconstruction improves without target degradation
before the completion/attribute decoder is jointly unfrozen in the next gate.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [
    str(PROJECT / "src"),
    str(VENDOR / "uco3d"),
    str(VENDOR),
    "/root/vggt",
    "/root/genvggt360/vendor",
]

from completion_head import ObjectFrame
from joint_gaussian_set import (
    apply_joint_patch_depth,
    apply_joint_view_gauge,
    joint_gauge_regularizer,
    joint_gauge_statistics,
    joint_patch_depth_regularizers,
    joint_patch_depth_statistics,
)
from gaussian_render_helpers import prepare_cameras, rasterize, view_metrics
from train_anisotropic_real_k import align_dataset_cameras, forward_real_k
from train_visibility_complement_field import (
    decode_field,
    load_model_and_field,
)
from completion_head import estimate_anisotropic_frame, predicted_foreground_probability
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


GAUSSIAN_KEYS = ("xyz", "rotation", "scale", "opacity", "color")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--initial-field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def choose_records(records: list[dict], count: int) -> list[dict]:
    if len(records) < count:
        raise ValueError(f"requested {count} records from only {len(records)}")
    # The frozen manifests are already deterministically shuffled.  Striding
    # through the complete manifest avoids selecting one contiguous category.
    indices = np.linspace(0, len(records) - 1, count).round().astype(int)
    return [records[int(index)] for index in indices]


def initial_object_frame(prediction, sample, foreground_quantile: float):
    foreground = predicted_foreground_probability(
        prediction,
        sample["valid"],
        int(sample["condition_count"]),
        foreground_quantile=foreground_quantile,
    )
    estimated = estimate_anisotropic_frame(
        prediction,
        foreground,
        sample["valid"],
        int(sample["condition_count"]),
    )
    return ObjectFrame(
        centre=estimated.centre,
        radius=estimated.radius,
        base_scale=estimated.base_scale,
    )


def joint_decode(field, prediction, tokens, sample, config):
    image_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    token_hw = (image_hw[0] // 14, image_hw[1] // 14)
    frame0 = initial_object_frame(
        prediction, sample, float(config.get("foreground_quantile", 0.90))
    )
    gauge = field.predict_joint_view_gauge(
        tokens[:, : int(sample["condition_count"])], token_hw=token_hw
    )
    corrected = apply_joint_view_gauge(
        prediction, gauge, frame0.centre, frame0.radius
    )
    patch_depth = field.predict_joint_patch_depth(
        tokens[:, : int(sample["condition_count"])], token_hw=token_hw
    )
    source_extrinsics, _, _ = prepare_cameras(
        prediction, image_hw, source_hw=image_hw
    )
    corrected = apply_joint_patch_depth(
        corrected, patch_depth, source_extrinsics, image_hw
    )
    # The existing Teacher-trained missing-surface decoder remains frozen in
    # gate 1.  Its anchors are recomputed from the corrected visible geometry,
    # so the final render is already one corrected visible+missing set.
    with torch.no_grad():
        completion, _, _, frame, _ = decode_field(
            field, corrected, tokens, sample, config
        )
    return corrected, completion, frame, gauge, patch_depth


def select_dense_indices(prediction, valid, budget_per_view: int):
    """Mix high-opacity and uniform source pixels with a fixed view budget."""

    opacity = prediction["gaussians"]["opacity"][0, :, :, 0].float()
    valid_flat = valid.flatten(1).to(opacity.device)
    selections = []
    for view in range(opacity.shape[0]):
        available = torch.nonzero(valid_flat[view], as_tuple=False)[:, 0]
        keep = min(int(budget_per_view), int(available.numel()))
        if keep <= 0:
            raise RuntimeError(f"view {view} has no valid Gaussian")
        top_count = keep // 2
        uniform_count = keep - top_count
        top_local = torch.topk(
            opacity[view, available], k=max(top_count, 1), sorted=False
        ).indices[:top_count]
        top = available[top_local]
        uniform_local = torch.linspace(
            0, available.numel() - 1, max(uniform_count, 1),
            device=available.device,
        ).round().long()[:uniform_count]
        uniform = available[uniform_local]
        selected = torch.unique(torch.cat((top, uniform)), sorted=False)
        if selected.numel() < keep:
            chosen = torch.zeros_like(valid_flat[view])
            chosen[selected] = True
            remainder = available[~chosen[available]][: keep - selected.numel()]
            selected = torch.cat((selected, remainder))
        selections.append(selected[:keep])
    return selections


def gather_dense(prediction, selections):
    result = {}
    for key in GAUSSIAN_KEYS:
        value = prediction["gaussians"][key][0]
        result[key] = torch.cat(
            [value[view, index].float() for view, index in enumerate(selections)],
            dim=0,
        )
    return result


def merge_joint(base, completion):
    return {
        key: torch.cat((base[key], completion[key].detach().float()), dim=0)
        for key in GAUSSIAN_KEYS
    }


def scale_intrinsics(intrinsics, source_hw, output_hw):
    source_h, source_w = source_hw
    output_h, output_w = output_hw
    transform = intrinsics.new_tensor(
        [[output_w / source_w, 0.0, 0.0],
         [0.0, output_h / source_h, 0.0],
         [0.0, 0.0, 1.0]]
    )
    return transform[None] @ intrinsics


def resized_view_tensors(images, masks, valids, output_hw, device):
    targets = F.interpolate(
        images.float().to(device), output_hw,
        mode="bilinear", align_corners=False, antialias=True,
    )
    object_masks = F.interpolate(
        masks[:, None].float().to(device), output_hw, mode="nearest"
    )[:, 0]
    valid_masks = F.interpolate(
        valids[:, None].float().to(device), output_hw, mode="nearest"
    )[:, 0]
    return targets, object_masks, valid_masks


def render_metric_rows(
    gaussians, extrinsics, intrinsics, bottom,
    images, masks, valids, output_hw, slots,
    full_loss_weight=1.0,
    object_l1_weight=0.20,
    object_dssim_weight=0.0,
    reference_gaussians=None,
    reference_loss_weight=0.0,
):
    targets, object_masks, valid_masks = resized_view_tensors(
        images, masks, valids, output_hw, extrinsics.device
    )
    rows = []
    losses = []
    for slot in slots:
        rgb, alpha = rasterize(
            gaussians, extrinsics[slot], intrinsics[slot], bottom, output_hw
        )
        metric = view_metrics(
            rgb, alpha, targets[slot], object_masks[slot], valid_masks[slot]
        )
        view_loss = (
            float(full_loss_weight) * metric["loss"]
            + float(object_l1_weight) * metric["object_loss"]
            + float(object_dssim_weight) * metric["object_dssim_loss"]
        )
        preservation_loss = rgb.new_zeros(())
        if reference_gaussians is not None and float(reference_loss_weight) > 0.0:
            with torch.no_grad():
                reference_rgb, reference_alpha = rasterize(
                    reference_gaussians,
                    extrinsics[slot],
                    intrinsics[slot],
                    bottom,
                    output_hw,
                )
            valid = valid_masks[slot]
            pixels = valid.sum().clamp_min(1.0)
            rgb_difference = (rgb - reference_rgb).abs().mean(0)
            alpha_difference = (alpha - reference_alpha).abs()
            preservation_loss = (
                (rgb_difference * valid).sum() / pixels
                + 0.25 * (alpha_difference * valid).sum() / pixels
            )
            view_loss = view_loss + float(reference_loss_weight) * preservation_loss
        losses.append(view_loss)
        rows.append({
            key: value for key, value in metric.items()
            if key not in ("loss", "object_loss", "object_dssim_loss")
        })
        rows[-1]["anchor_preservation_l1"] = float(preservation_loss.detach())
    return torch.stack(losses).mean(), rows


def mean(rows, key):
    return float(np.mean([float(row[key]) for row in rows]))


def run_case(
    model, field, adapter, record, config, device, dtype,
    step, k, training: bool,
):
    sample = adapter.load_sample(
        record,
        step=step,
        condition_count=k,
        target_count=int(config["target_views"]),
        policy="distributed" if (step // max(k, 1)) % 2 == 0 else "clustered",
    )
    prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
    corrected, completion, frame, gauge, patch_depth = joint_decode(
        field, prediction, tokens, sample, config
    )
    selections = select_dense_indices(
        prediction, sample["valid"], int(config["base_budget_per_view"])
    )
    baseline = gather_dense(prediction, selections)
    corrected_base = gather_dense(corrected, selections)
    # The paired baseline must contain the exact same frozen completion set.
    # Otherwise the reported delta would mix the old completion contribution
    # with the new relative-gauge correction and could falsely accept gate 1.
    baseline_joint = merge_joint(baseline, completion)
    candidate = merge_joint(corrected_base, completion)

    source_hw = tuple(int(value) for value in sample["input"].shape[-2:])
    render_hw = tuple(int(value) for value in config["render_hw"])
    condition_extrinsics, condition_intrinsics, bottom = prepare_cameras(
        prediction, render_hw, source_hw=source_hw
    )
    if training:
        count = min(int(config.get("condition_views_per_step", 2)), k)
        condition_slots = [int((step + offset * k // count) % k) for offset in range(count)]
    else:
        condition_slots = list(range(k))

    with torch.no_grad():
        baseline_condition_loss, baseline_condition = render_metric_rows(
            baseline_joint,
            condition_extrinsics,
            condition_intrinsics,
            bottom,
            sample["condition_gt"],
            sample["condition_mask"],
            sample["valid"],
            render_hw,
            condition_slots,
        )
    candidate_condition_loss, candidate_condition = render_metric_rows(
        candidate,
        condition_extrinsics,
        condition_intrinsics,
        bottom,
        sample["condition_gt"],
        sample["condition_mask"],
        sample["valid"],
        render_hw,
        condition_slots,
    )

    target_extrinsics, target_intrinsics, alignment = align_dataset_cameras(
        prediction,
        sample,
        frame,
        device,
        mode=str(config.get("camera_alignment_mode", "hybrid_condition_sim3")),
    )
    target_intrinsics = scale_intrinsics(target_intrinsics, source_hw, render_hw)
    target_bottom = target_extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    target_slots = list(range(len(target_extrinsics)))
    with torch.no_grad():
        baseline_target_loss, baseline_target = render_metric_rows(
            baseline_joint,
            target_extrinsics,
            target_intrinsics,
            target_bottom,
            sample["target_gt"],
            sample["target_mask"],
            sample["target_valid"],
            render_hw,
            target_slots,
        )
    candidate_target_loss, candidate_target = render_metric_rows(
        candidate,
        target_extrinsics,
        target_intrinsics,
        target_bottom,
        sample["target_gt"],
        sample["target_mask"],
        sample["target_valid"],
        render_hw,
        target_slots,
    )

    gauge_loss = joint_gauge_regularizer(gauge)
    patch_identity_loss, patch_smoothness_loss = joint_patch_depth_regularizers(
        patch_depth
    )
    rank_margin = float(config.get("input_rank_margin", 0.002))
    rank_loss = F.relu(
        candidate_condition_loss - baseline_condition_loss.detach() + rank_margin
    )
    loss = (
        float(config.get("condition_loss_weight", 1.0)) * candidate_condition_loss
        + float(config.get("target_loss_weight", 0.5)) * candidate_target_loss
        + float(config.get("input_rank_weight", 0.5)) * rank_loss
        + float(config.get("gauge_identity_weight", 0.05)) * gauge_loss
        + float(config.get("patch_depth_identity_weight", 0.02))
        * patch_identity_loss
        + float(config.get("patch_depth_smoothness_weight", 0.05))
        * patch_smoothness_loss
    )
    row = {
        "scene": record["sequence_name"],
        "k": int(k),
        "loss": float(loss.detach()),
        "condition_psnr_base": mean(baseline_condition, "psnr"),
        "condition_psnr_joint": mean(candidate_condition, "psnr"),
        "condition_ssim_base": mean(baseline_condition, "ssim"),
        "condition_ssim_joint": mean(candidate_condition, "ssim"),
        "target_psnr_base": mean(baseline_target, "psnr"),
        "target_psnr_joint": mean(candidate_target, "psnr"),
        "target_ssim_base": mean(baseline_target, "ssim"),
        "target_ssim_joint": mean(candidate_target, "ssim"),
        "alignment_centre_error": float(
            alignment.get("condition_centre_alignment_error", float("nan"))
        ),
        "alignment_rotation_deg": float(
            alignment.get("condition_rotation_alignment_deg", float("nan"))
        ),
        "base_gaussian_count": int(baseline["xyz"].shape[0]),
        "completion_gaussian_count": int(completion["xyz"].shape[0]),
        **joint_gauge_statistics(gauge),
        **joint_patch_depth_statistics(patch_depth),
    }
    return loss, row


def aggregate_validation(rows):
    result = {}
    for k in sorted({int(row["k"]) for row in rows}):
        selected = [row for row in rows if int(row["k"]) == k]
        keys = [
            "condition_psnr_base", "condition_psnr_joint",
            "condition_ssim_base", "condition_ssim_joint",
            "target_psnr_base", "target_psnr_joint",
            "target_ssim_base", "target_ssim_joint",
            "joint_rotation_mean_deg", "joint_translation_ratio_mean",
        ]
        payload = {key: mean(selected, key) for key in keys}
        payload["condition_psnr_delta"] = (
            payload["condition_psnr_joint"] - payload["condition_psnr_base"]
        )
        payload["target_psnr_delta"] = (
            payload["target_psnr_joint"] - payload["target_psnr_base"]
        )
        result[f"k{k}"] = payload
    return result


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if not bool(config.get("joint_view_gauge_correction", False)):
        raise RuntimeError("joint_view_gauge_correction must be enabled")
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    if protocol["leakage_guards"]["test_split_read"] is not False:
        raise RuntimeError("sealed test split guard is not active")
    train_records = choose_records(
        protocol["train_scenes"], int(config["train_scenes"])
    )
    validation_records = choose_records(
        protocol["validation_scenes"], int(config["validation_scenes"])
    )
    if args.smoke_only:
        train_records = train_records[:2]
        validation_records = validation_records[:1]
        config["validation_condition_counts"] = [2, 8]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model_args = argparse.Namespace(
        stage2a=args.stage2a,
        initial_field=args.initial_field,
        resume_checkpoint=None,
        initial_object_head=PROJECT / "outputs/unused.pt",
    )
    model, field, warm_start = load_model_and_field(model_args, config, device)
    field.requires_grad_(False).eval()
    if field.joint_view_gauge_head is None:
        raise RuntimeError("joint view-gauge head was not constructed")
    trainable_modules = []
    if bool(config.get("train_joint_view_gauge_head", True)):
        field.joint_view_gauge_head.requires_grad_(True).train()
        trainable_modules.append(field.joint_view_gauge_head)
    if field.joint_patch_depth_head is not None and bool(
        config.get("train_joint_patch_depth_head", True)
    ):
        field.joint_patch_depth_head.requires_grad_(True).train()
        trainable_modules.append(field.joint_patch_depth_head)
    if not trainable_modules:
        raise RuntimeError("no joint correction module selected for training")
    trainable_parameters = [
        parameter for module in trainable_modules for parameter in module.parameters()
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=float(config["learning_rate"]),
        weight_decay=0.01,
    )

    image_hw = tuple(int(value) for value in config["input_hw"])
    adapter = UCO3DRealKAdapter(
        args.uco3d_root,
        train_records + validation_records,
        image_size=image_hw,
        load_teacher_gaussians=False,
    )
    steps = 2 if args.smoke_only else int(config["steps"])
    counts = [int(value) for value in config["condition_counts"]]
    trace = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for step in range(steps):
        record = train_records[step % len(train_records)]
        k = counts[step % len(counts)]
        optimizer.zero_grad(set_to_none=True)
        loss, row = run_case(
            model, field, adapter, record, config, device, dtype,
            step=step, k=k, training=True,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite joint loss at step {step + 1}")
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters, 1.0
        )
        optimizer.step()
        row.update({
            "step": step + 1,
            "gradient_norm": float(gradient_norm),
            "elapsed_seconds": time.perf_counter() - started,
        })
        trace.append(row)
        print(
            f"[train {step + 1}/{steps}] scene={row['scene']} K={k} "
            f"loss={row['loss']:.4f} "
            f"input={row['condition_psnr_base']:.3f}->{row['condition_psnr_joint']:.3f} "
            f"target={row['target_psnr_base']:.3f}->{row['target_psnr_joint']:.3f} "
            f"rot={row['joint_rotation_mean_deg']:.3f}deg "
            f"trans={row['joint_translation_ratio_mean']:.4f} "
            f"depth={row['joint_depth_scale_min']:.5f}-"
            f"{row['joint_depth_scale_max']:.5f} "
            f"grad={row['gradient_norm']:.4f}",
            flush=True,
        )
        checkpoint_every = int(config.get("checkpoint_every", 50))
        if (step + 1) % checkpoint_every == 0 or step + 1 == steps:
            payload = {
                "step": step + 1,
                "field": field.state_dict(),
                "optimizer": optimizer.state_dict(),
                "trace": trace,
                "config": config,
                "warm_start": warm_start,
            }
            torch.save(payload, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(
                json.dumps(trace, indent=2) + "\n"
            )

    validation_rows = []
    validation_counts = [int(value) for value in config["validation_condition_counts"]]
    field.eval()
    for scene_index, record in enumerate(validation_records):
        for k in validation_counts:
            with torch.set_grad_enabled(False):
                _, row = run_case(
                    model, field, adapter, record, config, device, dtype,
                    step=300000 + scene_index, k=k, training=False,
                )
            validation_rows.append(row)
            print(
                f"[val {len(validation_rows)}/{len(validation_records) * len(validation_counts)}] "
                f"scene={row['scene']} K={k} "
                f"input={row['condition_psnr_base']:.3f}->{row['condition_psnr_joint']:.3f} "
                f"target={row['target_psnr_base']:.3f}->{row['target_psnr_joint']:.3f}",
                flush=True,
            )
            torch.cuda.empty_cache()
    paired = {
        "protocol": "uco3d_native_rectangular_h518_w924_joint_gaussian_set_gate1",
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "rows": validation_rows,
        "aggregate": aggregate_validation(validation_rows),
    }
    (args.output / "paired_validation.json").write_text(
        json.dumps(paired, indent=2) + "\n"
    )
    summary = {
        "stage": (
            "joint_patch_ray_depth_gaussian_set_gate2"
            if bool(config.get("joint_patch_depth_correction", False))
            else "joint_visible_missing_gaussian_set_gate1"
        ),
        "completed": True,
        "steps": steps,
        "train_scenes": len(train_records),
        "validation_scenes": len(validation_records),
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "aggregate": paired["aggregate"],
        "acceptance": {
            "input_psnr_delta_positive": all(
                value["condition_psnr_delta"] > 0.0
                for key, value in paired["aggregate"].items()
                if key != "k1"
            ),
            "target_psnr_not_below_minus_0p05": all(
                value["target_psnr_delta"] >= -0.05
                for value in paired["aggregate"].values()
            ),
        },
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

