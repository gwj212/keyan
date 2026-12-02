"""Train the 300-scene VGGT -> N1 surface-flow -> Gaussian bridge.

Teacher Gaussians and uCO3D cameras are labels only.  Inference candidates,
visible surfaces, image features and the canonical gauge all come from the
input images through frozen VGGT and frozen AdaPoinTr.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import train_adapointr_vggt_gaussian_bridge as legacy
from vggt_conditioned_surface_token_flow import (
    VGGTConditionedSurfaceGaussianBridge,
    load_decoder_initialization,
    load_teacher_flow_initialization,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--adapointr-checkpoint", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--flow-initialize", type=Path, required=True)
    parser.add_argument("--decoder-initialize", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def joint_loss(model, case, config, device):
    loss, metrics, prediction = legacy.bridge_loss(
        model, case, config, device
    )
    row = legacy.move_case(case, device)
    labels = row["ownership"]
    positive = labels > 0.5
    slot = row["slot_ownership"]
    slot_weight = slot / slot.sum(dim=-1, keepdim=True).clamp_min(1.0)
    target_center = (
        row["target_grouped"][..., :3] * slot_weight[..., None]
    ).sum(dim=2)
    if bool(positive.any()):
        center_loss = F.smooth_l1_loss(
            prediction["refined_centers"][positive], target_center[positive],
            beta=0.02,
        )
    else:
        center_loss = prediction["refined_centers"].sum() * 0.0
    positives = labels.sum().clamp_min(1.0)
    negatives = (labels.numel() - labels.sum()).clamp_min(1.0)
    flow_bce = F.binary_cross_entropy_with_logits(
        prediction["flow_existence_logits"], labels,
        pos_weight=(negatives / positives).clamp(1.0, 12.0),
    )
    flow_probability = torch.sigmoid(prediction["flow_existence_logits"])
    count_loss = (
        flow_probability.sum(dim=1) - labels.sum(dim=1)
    ).abs().mean() / labels.shape[1]
    visible_distance = row["geometry"][..., 3]
    intrusion = (
        flow_probability
        * F.relu(float(config["visible_guard_margin"]) - visible_distance)
    ).mean()
    total = (
        loss
        + float(config["flow_center_weight"]) * center_loss
        + float(config["flow_existence_weight"]) * flow_bce
        + float(config["flow_count_weight"]) * count_loss
        + float(config["visible_guard_weight"]) * intrusion
    )
    metrics.update({
        "flow_center": float(center_loss.detach()),
        "flow_existence_bce": float(flow_bce.detach()),
        "flow_count": float(count_loss.detach()),
        "visible_intrusion": float(intrusion.detach()),
        "flow_predicted_count": float(flow_probability.sum().detach()),
        "image_gate": float(prediction["image_gate"].detach()),
    })
    return total, metrics, prediction


@torch.no_grad()
def validate(model, cases, config, device, step):
    model.eval()
    rows = []
    for case in cases:
        _, metrics, prediction = joint_loss(model, case, config, device)
        probability = torch.sigmoid(prediction["ownership_logits"][0])
        slot_probability = torch.sigmoid(
            prediction["slot_occupancy_logits"][0]
        )
        active = (probability[:, None] >= 0.5) & (slot_probability >= 0.5)
        predicted = prediction["xyz_grouped"][0][active]
        hidden = case["hidden_xyz"].to(device)
        coverage = (
            float(torch.cdist(hidden, predicted).amin(dim=1).mean())
            if len(predicted) else 2.0
        )
        rows.append({
            "step": step, "scene": case["scene"], "K": case["K"],
            "accepted_groups": int((probability >= 0.5).sum()),
            "accepted_gaussians": int(active.sum()),
            "hidden_coverage_mean": coverage,
            **metrics,
        })
    by_k = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in rows if row["K"] == k]
        numeric = [
            name for name, value in subset[0].items()
            if isinstance(value, (int, float)) and name not in ("step", "K")
        ]
        by_k[str(k)] = {
            name: float(np.mean([row[name] for row in subset]))
            for name in numeric
        }
    # K8 is a preservation/safety case and intentionally predicts no
    # completion; do not reward it for hallucinating hidden Teacher points.
    score = float(np.mean([
        by_k[str(k)]["hidden_coverage_mean"]
        + by_k[str(k)]["local_ot"]
        + 0.25 * by_k[str(k)]["color_l1"]
        + 0.10 * by_k[str(k)]["scale_l1"]
        + 0.10 * (1.0 - by_k[str(k)]["ownership_recall"])
        + 0.05 * (1.0 - by_k[str(k)]["ownership_precision"])
        for k in (1, 2, 4)
    ]))
    model.train()
    print(
        f"[validation-summary] step={step} score={score:.6f} "
        f"by_k={json.dumps(by_k)}", flush=True,
    )
    return score, by_k, rows


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke_only:
        config.update(
            maximum_steps=2, minimum_steps=0, validation_every=1,
            checkpoint_every=1, early_stop_patience=10,
        )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device, dtype = torch.device("cuda:0"), torch.bfloat16

    selected = json.loads(
        (args.selection_run_dir / "selected_protocol_records.json").read_text()
    )
    protocol = legacy.load_uco3d_protocol(args.uco3d_protocol_dir)
    train_by_name = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    val_by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = [train_by_name[name] for name in selected["train"]]
    val_records = [val_by_name[name] for name in selected["validation"]]
    if args.smoke_only:
        train_records, val_records = train_records[:2], val_records[:1]
    adapter = legacy.UCO3DRealKAdapter(
        args.uco3d_root, train_records + val_records,
        load_teacher_gaussians=True,
        preprocess_mode="vggt_long_side_crop", long_side=518,
        patch_size=14, minimum_short_side=168,
    )
    vggt = legacy.load_vggt(args.stage2a, device)
    prior = legacy.load_adapointr(
        args.pointr_root, args.adapointr_checkpoint, device
    )

    cache_started = time.time()
    train_cases, val_cases = [], []
    for split, records, destination, base_step in (
        ("train", train_records, train_cases, int(config["train_step_base"])),
        ("validation", val_records, val_cases, int(config["validation_step_base"])),
    ):
        for scene_index, record in enumerate(records):
            for k in (1, 2, 4, 8):
                policy = "distributed" if (scene_index + k) % 2 == 0 else "clustered"
                prepared = legacy.make_case(
                    prior, vggt, adapter, record,
                    base_step + scene_index * 4 + k, k, policy,
                    config, device, dtype,
                )
                if prepared is not None:
                    case, runtime = prepared
                    if k >= int(config["zero_completion_from_k"]):
                        case["ownership"].zero_()
                        case["slot_ownership"].zero_()
                    destination.append(case)
                    del runtime
                torch.cuda.empty_cache()
            print(
                f"[cache {split} {scene_index+1}/{len(records)}] "
                f"scene={record['sequence_name']} cases={len(destination)} "
                f"elapsed={time.time()-cache_started:.1f}s", flush=True,
            )
    if not train_cases or not val_cases:
        raise RuntimeError("no valid joint bridge cases were cached")
    del vggt, prior
    torch.cuda.empty_cache()

    model = VGGTConditionedSurfaceGaussianBridge(
        geometry_dim=int(config["geometry_dim"]),
        model_dim=int(config["model_dim"]),
        heads=int(config["heads"]), depth=int(config["depth"]),
        slots_per_candidate=int(config["slots_per_candidate"]),
        maximum_offset=float(config["maximum_offset"]),
        context_count=int(config["visible_context_count"]),
        context_slots=int(config["visible_context_slots"]),
        flow_steps=int(config["validation_flow_steps"]),
        flow_noise_scale=float(config["flow_noise_scale"]),
    ).to(device)
    flow_checkpoint = torch.load(
        args.flow_initialize, map_location="cpu", weights_only=False
    )
    decoder_checkpoint = torch.load(
        args.decoder_initialize, map_location="cpu", weights_only=False
    )
    flow_info = load_teacher_flow_initialization(model, flow_checkpoint)
    decoder_info = load_decoder_initialization(model, decoder_checkpoint)
    print(
        f"[warm-start] flow_compatible={flow_info[0]} "
        f"flow_missing={len(flow_info[1])} decoder_compatible={decoder_info[0]} "
        f"decoder_missing={len(decoder_info[1])}", flush=True,
    )

    optimizer = torch.optim.AdamW([
        {"params": model.flow_prior.parameters(), "lr": float(config["learning_rate"])},
        {"params": model.decoder.parameters(), "lr": float(config["decoder_learning_rate"])},
        {"params": [model.decoder_ownership_scale], "lr": float(config["learning_rate"])},
    ], weight_decay=float(config["weight_decay"]), amsgrad=True)
    maximum_steps = int(config["maximum_steps"])
    warmup = int(config["warmup_steps"])
    minimum_ratio = float(config["minimum_learning_rate"]) / float(config["learning_rate"])
    def factor(step):
        if step < warmup:
            return max(1e-3, (step + 1) / max(warmup, 1))
        progress = min(1.0, (step - warmup) / max(maximum_steps - warmup, 1))
        return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    trace, best, best_event, bad = [], float("inf"), None, 0
    started = time.time()
    order = random.Random(seed)
    for step in range(1, maximum_steps + 1):
        if (step - 1) % len(train_cases) == 0:
            order.shuffle(train_cases)
        case = train_cases[(step - 1) % len(train_cases)]
        model.train(); optimizer.zero_grad(set_to_none=True)
        loss, metrics, _ = joint_loss(model, case, config, device)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite joint loss at step {step}")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(config["gradient_clip"])
        )
        if not torch.isfinite(gradient):
            raise FloatingPointError(f"non-finite joint gradient at step {step}")
        optimizer.step(); scheduler.step()
        event = {
            "step": step, "scene": case["scene"], "K": case["K"],
            "loss": float(loss.detach()), "grad_norm": float(gradient),
            "lr": float(optimizer.param_groups[0]["lr"]), **metrics,
        }
        trace.append(event)
        if step == 1 or step % 25 == 0:
            print(
                f"[train {step}/{maximum_steps}] scene={case['scene']} K={case['K']} "
                f"loss={event['loss']:.5f} center={event['flow_center']:.4f} "
                f"own_p={event['ownership_precision']:.3f} "
                f"own_r={event['ownership_recall']:.3f} "
                f"count={event['flow_predicted_count']:.1f} "
                f"gate={event['image_gate']:.3f} grad={event['grad_norm']:.3f}",
                flush=True,
            )
        if step % int(config["checkpoint_every"]) == 0:
            torch.save({
                "step": step, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "config": config,
            }, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(
                json.dumps(trace, indent=2) + "\n"
            )
        if step % int(config["validation_every"]) == 0 or step == maximum_steps:
            score, by_k, rows = validate(model, val_cases, config, device, step)
            current = {"step": step, "score": score, "by_k": by_k}
            if score < best - float(config["early_stop_min_delta"]):
                best, best_event, bad = score, current, 0
                torch.save({
                    "step": step, "model": model.state_dict(),
                    "config": config, "score": score, "by_k": by_k,
                }, args.output / "best.pt")
            else:
                bad += 1
            (args.output / "validation_latest.json").write_text(json.dumps({
                **current, "rows": rows, "test_split_accessed": False,
            }, indent=2) + "\n")
            print(
                f"[early-stop-audit] step={step} best={best:.6f} "
                f"bad={bad}/{config['early_stop_patience']}", flush=True,
            )
            if step >= int(config["minimum_steps"]) and bad >= int(config["early_stop_patience"]):
                print(f"[early-stop] step={step}", flush=True)
                break

    final_step = trace[-1]["step"]
    best_checkpoint = torch.load(
        args.output / "best.pt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(best_checkpoint["model"])
    shutil.copy2(args.output / "best.pt", args.output / "best_joint.pt")

    # Phase B: sparse real target-view render adaptation.  Teacher geometry
    # remains the local supervision, while target RGB/mask and condition-view
    # preservation prevent the bridge from improving 3D distance by painting
    # over the already reconstructed visible surface.
    vggt = legacy.load_vggt(args.stage2a, device)
    prior = legacy.load_adapointr(
        args.pointr_root, args.adapointr_checkpoint, device
    )
    render_steps = int(config.get("render_finetune_steps", 0))
    if args.smoke_only:
        render_steps = min(render_steps, 1)
    render_trace = []
    if render_steps > 0:
        render_optimizer = torch.optim.AdamW(
            model.parameters(), lr=float(config["render_learning_rate"]),
            weight_decay=float(config["weight_decay"]), amsgrad=True,
        )
        k_schedule = (1, 1, 2, 2, 4, 8)
        for render_step in range(1, render_steps + 1):
            record = train_records[(render_step * 17 - 1) % len(train_records)]
            k = k_schedule[(render_step - 1) % len(k_schedule)]
            policy = "distributed" if render_step % 2 == 0 else "clustered"
            prepared = legacy.make_case(
                prior, vggt, adapter, record,
                int(config["render_step_base"]) + render_step,
                k, policy, config, device, dtype,
            )
            if prepared is None:
                continue
            case, runtime = prepared
            if k >= int(config["zero_completion_from_k"]):
                case["ownership"].zero_(); case["slot_ownership"].zero_()
            model.train(); render_optimizer.zero_grad(set_to_none=True)
            local_loss, local_metrics, prediction = joint_loss(
                model, case, config, device
            )
            image_loss, image_metrics = legacy.render_finetune_loss(
                prediction, runtime, config, render_step
            )
            total = float(config["render_local_weight"]) * local_loss + image_loss
            if not torch.isfinite(total):
                raise FloatingPointError(
                    f"non-finite render adaptation loss at step {render_step}"
                )
            total.backward()
            gradient = torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(config["gradient_clip"])
            )
            if not torch.isfinite(gradient):
                raise FloatingPointError(
                    f"non-finite render adaptation gradient at step {render_step}"
                )
            render_optimizer.step()
            row = {
                "step": render_step, "scene": case["scene"], "K": k,
                "loss": float(total.detach()), "grad_norm": float(gradient),
                **local_metrics, **image_metrics,
            }
            render_trace.append(row)
            if render_step == 1 or render_step % 10 == 0:
                print(
                    f"[render-train {render_step}/{render_steps}] "
                    f"scene={case['scene']} K={k} loss={row['loss']:.5f} "
                    f"object={row['render_object_l1']:.4f} "
                    f"dssim={row['render_object_dssim']:.4f} "
                    f"preserve={row['input_preservation']:.5f} "
                    f"grad={row['grad_norm']:.3f}", flush=True,
                )
            if render_step % 25 == 0 or render_step == render_steps:
                torch.save({
                    "step": render_step, "model": model.state_dict(),
                    "config": config, "phase": "render_adaptation",
                }, args.output / "render_last.pt")
                (args.output / "render_train_trace.json").write_text(
                    json.dumps(render_trace, indent=2) + "\n"
                )
            del runtime, prediction
            torch.cuda.empty_cache()
        torch.save({
            "step": render_steps, "model": model.state_dict(),
            "config": config, "phase": "render_adaptation",
        }, args.output / "best_render.pt")

    score, by_k, rows = validate(
        model, val_cases, config, device, int(best_checkpoint["step"])
    )

    # Real target/input render validation recomputes VGGT from RGB; no cached
    # Teacher centres or dataset cameras are consumed at inference.
    render_by_k, render_rows, condition_by_k, condition_rows = legacy.render_validation(
        model, prior, vggt, adapter, val_records, config, device, dtype
    )
    (args.output / "paired_validation.json").write_text(json.dumps({
        "local_rows": rows, "local_by_k": by_k,
        "render_rows": render_rows, "render_by_k": render_by_k,
        "condition_rows": condition_rows,
        "condition_by_k": condition_by_k,
        "test_split_accessed": False, "test_used_for_tuning": False,
    }, indent=2) + "\n")
    summary = {
        "method": "vggt_conditioned_n1_rectified_flow_unified_gaussian_bridge",
        "completed": True, "steps": final_step,
        "render_finetune_steps": render_steps,
        "best": best_event, "best_checkpoint_step": int(best_checkpoint["step"]),
        "train_scenes": len(train_records), "validation_scenes": len(val_records),
        "train_cases": len(train_cases), "validation_cases": len(val_cases),
        "local_by_k": by_k, "render_by_k": render_by_k,
        "condition_render_by_k": condition_by_k,
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "cache_seconds": started - cache_started,
        "elapsed_seconds": time.time() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
        "vggt_frozen": True, "adapointr_frozen": True,
        "teacher_flow_warm_start": str(args.flow_initialize),
        "teacher_used_at_inference": False,
        "dataset_camera_required_at_inference": False,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
