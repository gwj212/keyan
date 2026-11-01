#!/usr/bin/env python3
"""C1 objective ablation for causal-attribution visibility optimization.

The sealed blind split is intentionally not accepted by this program.  Every
run starts from the accepted Stage-2A checkpoint, freezes MVGen/VGGT, and
optimizes only GeoDiffBridge (including its visibility gate).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


MODEL_CANVAS = 518


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (value * mask).sum() / mask.sum().clamp_min(1.0)


def summarize(rows: list[dict]) -> dict:
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float)) and key != "slot"})
    result = {}
    for key in keys:
        values = [float(row[key]) for row in rows if key in row and np.isfinite(row[key])]
        if values:
            result[key] = float(np.mean(values))
    if rows:
        result["empty_view_rate"] = float(np.mean([row["empty_view"] for row in rows]))
    return result


def rasterize(gs, selector, viewmat, intrinsic, size):
    from gsplat import rasterization

    rendered, alpha, _ = rasterization(
        means=gs["xyz"][selector],
        quats=gs["rotation"][selector],
        scales=gs["scale"][selector],
        opacities=gs["opacity"][selector].squeeze(-1),
        colors=gs["color"][selector],
        viewmats=viewmat,
        Ks=intrinsic,
        width=size,
        height=size,
        sh_degree=None,
        near_plane=0.01,
        far_plane=1e10,
    )
    rgb = rendered[0, :, :, :3].permute(2, 0, 1).clamp(0, 1)
    alpha = alpha[0, :, :, 0].clamp(0, 1)
    return rgb, alpha


def prepare_render(prediction, valid, object_masks, pose_fn, size, scene_gaussians):
    extrinsics, intrinsics = pose_fn(prediction["pose_enc"].float(), (MODEL_CANVAS, MODEL_CANVAS))
    extrinsics = extrinsics[0].float()
    intrinsics = intrinsics[0].float()
    scale = intrinsics.new_tensor([
        [size / MODEL_CANVAS, 0.0, 0.0],
        [0.0, size / MODEL_CANVAS, 0.0],
        [0.0, 0.0, 1.0],
    ])
    intrinsics = torch.matmul(scale.unsqueeze(0), intrinsics)
    gs = scene_gaussians(prediction, valid)
    valid_flat = valid.flatten(1).to(gs["xyz"].device)
    foreground = object_masks.flatten(1).to(gs["xyz"].device)[valid_flat]
    all_selector = torch.ones_like(foreground, dtype=torch.bool)
    bottom = extrinsics.new_tensor([[0.0, 0.0, 0.0, 1.0]])
    return extrinsics, intrinsics, gs, all_selector, foreground, bottom


def render_objective(
    prediction, targets, object_masks, valid, slots, pose_fn, ssim_fn,
    size, scene_gaussians, need_counterfactual,
):
    extrinsics, intrinsics, gs, all_selector, foreground, bottom = prepare_render(
        prediction, valid, object_masks, pose_fn, size, scene_gaussians
    )
    if not bool(foreground.any()) or bool(foreground.all()):
        need_counterfactual = False
    rows = []
    render_losses = []
    object_losses = []
    fg_shortfalls = []
    dominance_shortfalls = []
    bg_excesses = []
    leakages = []
    counterfactual_slots = []
    for slot in slots:
        target = F.interpolate(
            targets[slot : slot + 1].float(), (size, size), mode="bilinear",
            align_corners=False, antialias=True,
        )[0]
        target_mask = F.interpolate(
            object_masks[slot : slot + 1, None].float().to(target.device),
            (size, size), mode="nearest",
        )[0, 0]
        viewmat = torch.cat([extrinsics[slot], bottom], dim=0).unsqueeze(0)
        intrinsic = intrinsics[slot : slot + 1]
        full_rgb, full_alpha = rasterize(gs, all_selector, viewmat, intrinsic, size)
        l1 = F.l1_loss(full_rgb, target)
        dssim = 1.0 - ssim_fn(full_rgb[None], target[None])
        render_losses.append(0.8 * l1 + 0.2 * dssim)
        mask_pixels = target_mask.sum()
        if mask_pixels <= 0:
            continue
        pixel_l1 = (full_rgb - target).abs().mean(0)
        pixel_mse = ((full_rgb - target) ** 2).mean(0)
        object_l1 = masked_mean(pixel_l1, target_mask)
        object_mse = masked_mean(pixel_mse, target_mask)
        object_losses.append(object_l1)
        row = {
            "slot": slot,
            "psnr": float(-10.0 * math.log10(max(float(F.mse_loss(full_rgb, target)), 1e-10))),
            "ssim": float(1.0 - dssim),
            "l1": float(l1),
            "object_psnr": float(-10.0 * math.log10(max(float(object_mse), 1e-10))),
            "object_l1": float(object_l1),
            "full_alpha_in_object": float(masked_mean(full_alpha, target_mask)),
        }
        if need_counterfactual:
            fg_rgb, fg_alpha = rasterize(gs, foreground, viewmat, intrinsic, size)
            bg_rgb, bg_alpha = rasterize(gs, ~foreground, viewmat, intrinsic, size)
            fg_contribution = (full_rgb - bg_rgb).abs().mean(0)
            bg_interference = (full_rgb - fg_rgb).abs().mean(0)
            dominance = fg_alpha / (fg_alpha + bg_alpha + 1e-6)
            dilated = F.max_pool2d(target_mask[None, None], kernel_size=9, stride=1, padding=4)[0, 0]
            outside = 1.0 - dilated
            fg_shortfall = masked_mean(F.relu(0.08 - fg_contribution), target_mask)
            dominance_shortfall = masked_mean(F.relu(0.55 - dominance), target_mask)
            bg_excess = masked_mean(F.relu(bg_interference - 0.10), target_mask)
            leakage = masked_mean(fg_alpha, outside)
            fg_shortfalls.append(fg_shortfall)
            dominance_shortfalls.append(dominance_shortfall)
            bg_excesses.append(bg_excess)
            leakages.append(leakage)
            counterfactual_slots.append(slot)
            fg_value = masked_mean(fg_contribution, target_mask)
            dominance_value = masked_mean(dominance, target_mask)
            bg_value = masked_mean(bg_interference, target_mask)
            row.update({
                "foreground_alpha_in_object": float(masked_mean(fg_alpha, target_mask)),
                "background_alpha_in_object": float(masked_mean(bg_alpha, target_mask)),
                "foreground_alpha_dominance": float(dominance_value),
                "foreground_causal_rgb_contribution": float(fg_value),
                "background_causal_rgb_contribution": float(bg_value),
                "foreground_leakage": float(leakage),
                "empty_view": float((float(fg_value) < 0.05) or (float(dominance_value) < 0.30)),
            })
        else:
            row["empty_view"] = 0.0
        rows.append(row)

    zero = prediction["gaussians"]["opacity"].sum() * 0.0
    mean_or_zero = lambda values: torch.stack(values).mean() if values else zero
    return {
        "render": mean_or_zero(render_losses),
        "object_rgb": mean_or_zero(object_losses),
        "foreground_shortfall": mean_or_zero(fg_shortfalls),
        "dominance_shortfall": mean_or_zero(dominance_shortfalls),
        "background_excess": mean_or_zero(bg_excesses),
        "foreground_leakage": mean_or_zero(leakages),
        "foreground_shortfalls_per_view": fg_shortfalls,
        "counterfactual_slots": counterfactual_slots,
        "rows": rows,
    }


def evaluate(model, bridge, samples, device, dtype, pose_fn, ssim_fn, size, helpers):
    depth_metrics, normalized_log_depth, run_model, scene_gaussians = helpers
    model.eval()
    bridge.eval()
    rows = []
    with torch.inference_mode():
        for index, sample in enumerate(samples, 1):
            prediction, gate = run_model(model, bridge, sample, device, dtype, True)
            losses = render_objective(
                prediction, sample["gt"].to(device), sample["object_mask"], sample["valid"],
                list(range(1, len(sample["gt"]))), pose_fn, ssim_fn, size,
                scene_gaussians, True,
            )
            pred_depth = prediction["depth"][0].float()
            for row in losses["rows"]:
                row.update(depth_metrics(pred_depth[row["slot"]], sample["teacher_depth_raw"][row["slot"]]))
                row.update({"scene": sample["scene"], "visibility_gate_mean": float(gate.float().mean())})
                rows.append(row)
            print(f"VAL {index}/{len(samples)} {sample['scene']}", flush=True)
            del prediction, gate
            torch.cuda.empty_cache()
    return {"metrics": summarize(rows), "rows": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--variant",
        choices=("legacy", "mask_rgb", "cavo_low", "cavo_mid", "cavo_vis"),
        required=True,
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--manifest-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-train-scenes", type=int, default=40)
    parser.add_argument("--max-val-scenes", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--train-views", type=int, default=5)
    parser.add_argument("--render-size", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=20261031)
    parser.add_argument("--skip-initial-eval", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    sys.path[:0] = ["/root/vggt", "/root/seva_vggt/bridge"]
    import run_pipeline as rp
    from train_geodiff_vggt_stage1 import (
        GeoDiffBridge, depth_metrics, load_sample, normalized_log_depth,
        run_model, scene_gaussians,
    )
    from train_geodiff_vggt_stage2a import attach_object_masks, attach_teacher, subset_sample
    from vggt.models.vggt import VGGT
    from vggt.utils.gs_optimizer import ssim
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    protocol = json.loads(args.protocol.read_text())
    train_scenes = protocol["train_scenes"][: args.max_train_scenes]
    val_scenes = protocol["validation_scenes"][: args.max_val_scenes]
    train = [load_sample(scene, args.manifest_root / "train", args.cache_root, load_and_preprocess_images) for scene in train_scenes]
    val = [load_sample(scene, args.manifest_root / "validation", args.cache_root, load_and_preprocess_images) for scene in val_scenes]
    for sample in train + val:
        attach_teacher(sample, args.cache_root)
    for sample in train:
        attach_object_masks(sample, args.manifest_root / "train")
    for sample in val:
        attach_object_masks(sample, args.manifest_root / "validation")

    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    bridge = GeoDiffBridge(checkpoint["channels"])
    bridge.load_state_dict(checkpoint["bridge"])
    bridge.requires_grad_(True).cuda()
    if args.variant == "cavo_vis":
        # CAVO is fundamentally visibility supervision.  This ablation keeps
        # geometry-token adapters fixed and updates only the visibility MLP,
        # preventing camera/depth/shared-token drift.
        bridge.requires_grad_(False)
        bridge.visibility.requires_grad_(True)
    model = VGGT.from_pretrained(str(rp.DEFAULT_VGGT_MODEL), enable_gaussian=True)
    if hasattr(model.gaussian_head, "enable_color_head_after_init"):
        model.gaussian_head.enable_color_head_after_init()
    rp.load_reconstruction_checkpoint(model, Path("/root/vggt/ckpts/ckpt.pth"))
    model.load_state_dict(checkpoint["vggt_state"], strict=False)
    model.point_head = None
    model.track_head = None
    model.requires_grad_(False).cuda().eval()
    model._release_depth = True
    model._allow_dpt_token_grad = True
    # The bridge still needs gradients through frozen prediction heads.  Match
    # the accepted Stage-2A memory protocol so multi-view C1 runs fit A6000.
    model._depth_grad_checkpoint = True
    if getattr(model, "camera_head", None) is not None:
        model.camera_head._grad_checkpoint = True
    del checkpoint

    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    helpers = (depth_metrics, normalized_log_depth, run_model, scene_gaussians)
    protocol_record = {
        "variant": args.variant,
        "train_scenes": train_scenes,
        "validation_scenes": val_scenes,
        "blind_accessed": False,
        "trainable": (
            "GeoDiffBridge.visibility only; adapters, MVGen and VGGT frozen"
            if args.variant == "cavo_vis"
            else "GeoDiffBridge only; MVGen and all VGGT parameters frozen"
        ),
        "seed": args.seed,
    }
    (args.output / "protocol.json").write_text(json.dumps(protocol_record, indent=2) + "\n")

    if not args.skip_initial_eval:
        initial = evaluate(model, bridge, val, device, dtype, pose_encoding_to_extri_intri, ssim, args.render_size, helpers)
        (args.output / "validation_initial.json").write_text(json.dumps(initial, indent=2) + "\n")

    trainable_parameters = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(trainable_parameters, lr=args.lr, weight_decay=0.01)
    variant_weights = {
        "legacy": {"object": 0.0, "cavo": 0.0, "visibility": 0.002, "background": 1.0, "leakage": 0.25},
        "mask_rgb": {"object": 0.25, "cavo": 0.0, "visibility": 0.002, "background": 1.0, "leakage": 0.25},
        "cavo_low": {"object": 0.10, "cavo": 0.05, "visibility": 0.0, "background": 1.0, "leakage": 0.25},
        "cavo_mid": {"object": 0.10, "cavo": 0.15, "visibility": 0.0, "background": 1.0, "leakage": 0.25},
        # Avoid using the noisy mask-exterior alpha as a direct target in the
        # visibility-only test.  Background interference remains, but is
        # conservative so the full-image reconstruction cannot collapse.
        "cavo_vis": {"object": 0.05, "cavo": 0.10, "visibility": 0.0, "background": 0.25, "leakage": 0.0},
    }[args.variant]
    need_counterfactual = args.variant.startswith("cavo")
    trace = []
    started = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, args.epochs + 1):
        random.Random(args.seed + epoch).shuffle(train)
        bridge.train()
        model.eval()
        for index, full_sample in enumerate(train):
            generated = list(range(1, 8))
            offset = (index + epoch * 3) % len(generated)
            rotated = generated[offset:] + generated[:offset]
            indices = [0] + rotated[: args.train_views - 1]
            sample = subset_sample(full_sample, indices)
            target_slot = 1 + (index % (len(indices) - 1))
            optimizer.zero_grad(set_to_none=True)
            prediction, gate = run_model(model, bridge, sample, device, dtype, True)
            objectives = render_objective(
                prediction, sample["gt"].to(device), sample["object_mask"], sample["valid"],
                [0, target_slot], pose_encoding_to_extri_intri, ssim, args.render_size,
                scene_gaussians, need_counterfactual,
            )
            pred_depth = normalized_log_depth(prediction["depth"][0])
            teacher = sample["teacher_depth"].to(device).float()
            depth_loss = F.smooth_l1_loss(pred_depth, teacher, beta=0.1)
            visibility_reg = (1.0 - gate.float()).mean()
            cavo_loss = (
                objectives["foreground_shortfall"]
                + objectives["dominance_shortfall"]
                + variant_weights["background"] * objectives["background_excess"]
                + variant_weights["leakage"] * objectives["foreground_leakage"]
            )
            loss = (
                objectives["render"]
                + 0.05 * depth_loss
                + variant_weights["object"] * objectives["object_rgb"]
                + variant_weights["cavo"] * cavo_loss
                + variant_weights["visibility"] * visibility_reg
                + 1e-4 * bridge.last_residual_rms
            )
            loss.backward()
            nonfinite = {}
            for name, parameter in bridge.named_parameters():
                if parameter.grad is None:
                    continue
                bad = int((~torch.isfinite(parameter.grad)).sum())
                if bad:
                    nonfinite[name] = bad
                    parameter.grad.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_parameters, 1.0))
            optimizer.step()
            row = {
                "epoch": epoch, "index": index, "scene": sample["scene"],
                "view_indices": indices, "target_slot": target_slot,
                "loss": float(loss), "render_loss": float(objectives["render"]),
                "object_rgb_loss": float(objectives["object_rgb"]),
                "depth_loss": float(depth_loss), "cavo_loss": float(cavo_loss),
                "foreground_shortfall": float(objectives["foreground_shortfall"]),
                "dominance_shortfall": float(objectives["dominance_shortfall"]),
                "background_excess": float(objectives["background_excess"]),
                "foreground_leakage": float(objectives["foreground_leakage"]),
                "visibility_gate_mean": float(gate.float().mean()),
                "grad_norm": grad_norm, "nonfinite_gradients": nonfinite,
            }
            trace.append(row)
            print("TRAIN " + json.dumps(row), flush=True)
            del prediction, gate, loss
            torch.cuda.empty_cache()

    validation = evaluate(model, bridge, val, device, dtype, pose_encoding_to_extri_intri, ssim, args.render_size, helpers)
    (args.output / "validation_final.json").write_text(json.dumps(validation, indent=2) + "\n")
    torch.save({
        "stage": "C1", "variant": args.variant, "bridge": bridge.state_dict(),
        "channels": {key: module.feature[0].in_channels for key, module in (
            ("scale_1_8", bridge.adapters["4"]),
            ("scale_1_16", bridge.adapters["11"]),
            ("scale_1_32", bridge.adapters["17"]),
        )},
        "validation_metrics": validation["metrics"], "protocol": protocol_record,
    }, args.output / "final.pt")
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    summary = {
        "variant": args.variant, "weights": variant_weights,
        "validation_metrics": validation["metrics"],
        "training_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / (1024 ** 3),
        "nonfinite_steps": sum(bool(row["nonfinite_gradients"]) for row in trace),
        "blind_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("FINAL_SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
