#!/usr/bin/env python3
"""Domain-adapt official AdaPoinTr on uCO3D Teacher visibility pairs."""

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

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from evaluate_adapointr_teacher_centers import fibonacci_viewmats, visible_points
from teacher_3d_complement import deterministic_spatial_sample, projected_visibility
from train_anisotropic_real_k import dataset_cameras
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from uco3d_real_k_adapter import UCO3DRealKAdapter, load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    if args.smoke_only:
        config.update(maximum_steps=2, validation_every=1, minimum_steps=0)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")

    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    by_train = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    by_validation = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = [by_train[name] for name in selected["train"]]
    validation_records = [by_validation[name] for name in selected["validation"]]
    if args.smoke_only:
        train_records = train_records[:4]
        validation_records = validation_records[:2]
    visibility_mode = str(config.get("visibility_mode", "synthetic_fibonacci"))
    all_records = train_records + validation_records
    dataset = None
    real_adapter = None
    if visibility_mode == "real_camera_first_view_canonical":
        # Training-only cameras determine which Teacher splats are visible and
        # supply the first-view orientation used to construct the supervision.
        # The network receives only normalized point coordinates; no camera is
        # stored in a training pair or required at inference time.
        real_adapter = UCO3DRealKAdapter(
            args.uco3d_root, all_records, load_teacher_gaussians=True,
            preprocess_mode="vggt_long_side_crop", long_side=518,
            patch_size=14, minimum_short_side=168,
        )
    else:
        dataset = TeacherObjectDataset(
            args.uco3d_root, all_records,
            args.selection_run_dir / "frozen_protocol_subset_lists.json",
        )

    # Load the official model before caching so the compiled CUDA FPS operator
    # can construct deterministic 2048-point partial inputs efficiently.
    # VGGT/uCO3D dependencies and the official PoinTr repository both expose
    # a top-level ``utils`` package.  Isolate the latter before importing its
    # config/model factory; fully-qualified vggt.* modules remain loaded.
    for name in list(sys.modules):
        if name == "utils" or name.startswith("utils.") or name == "models":
            del sys.modules[name]
    sys.path.insert(0, str(args.pointr_root))
    pointr_utils = types.ModuleType("utils")
    pointr_utils.__path__ = [str(args.pointr_root / "utils")]
    pointr_utils.__package__ = "utils"
    sys.modules["utils"] = pointr_utils
    os.chdir(args.pointr_root)
    from pointnet2_ops import pointnet2_utils
    from utils.config import cfg_from_yaml_file
    from models import build_model_from_cfg

    official_config = cfg_from_yaml_file("cfgs/ShapeNet55_models/AdaPoinTr.yaml")
    model = build_model_from_cfg(official_config.model)
    initial = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state = {key.replace("module.", ""): value for key, value in initial["base_model"].items()}
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda:0")
    model.to(device)

    views = fibonacci_viewmats(8, device)
    condition_counts = tuple(int(value) for value in config["condition_counts"])

    @torch.no_grad()
    def sample(points, count=2048):
        if len(points) >= count:
            index = pointnet2_utils.furthest_point_sample(points[None].contiguous(), count)[0].long()
            return points[index]
        repeats = (count + len(points) - 1) // len(points)
        return points.repeat(repeats, 1)[:count]

    @torch.no_grad()
    def spatial_sample(points, count):
        indices = torch.arange(len(points), device=points.device)
        indices = deterministic_spatial_sample(points, indices, count)
        if len(indices) < count:
            repeats = (count + len(indices) - 1) // max(len(indices), 1)
            indices = indices.repeat(repeats)[:count]
        return points[indices]

    cache = {}
    cache_started = time.perf_counter()
    for record_index, record in enumerate(all_records):
        pairs = {}
        if visibility_mode == "real_camera_first_view_canonical":
            for k in condition_counts:
                loaded = None
                visible_mask = None
                # A few uCO3D frames contain almost no foreground.  Retry a
                # deterministic alternative input selection rather than
                # teaching AdaPoinTr that an empty frame is a partial object.
                for attempt in range(int(config.get("visibility_retries", 8))):
                    step = (
                        int(config.get("cache_step_base", 930000))
                        + record_index * 4 + k + attempt * 1009
                    )
                    policy = (
                        "distributed" if (record_index + k + attempt) % 2 == 0
                        else "clustered"
                    )
                    loaded = real_adapter.load_sample(
                        record, step=step, condition_count=k, target_count=1,
                        policy=policy,
                    )
                    if not loaded.get("teacher_gaussian_available", False):
                        continue
                    teacher = loaded["teacher_object_gaussians"]
                    xyz_native = teacher.means.to(device).float()
                    opacity = torch.sigmoid(teacher.opacities.flatten()).to(device)
                    active = torch.isfinite(xyz_native).all(dim=1) & (opacity > 0.02)
                    if getattr(teacher, "fg_mask", None) is not None:
                        active &= teacher.fg_mask.to(device).bool()
                    visibility, _ = projected_visibility(
                        teacher, loaded["condition_uco3d_cameras"],
                        int(config.get("teacher_visibility_size", 160)), device,
                    )
                    visible_mask = active & visibility.any(dim=0)
                    if int(visible_mask.sum()) >= 32:
                        break
                if loaded is None or visible_mask is None or int(visible_mask.sum()) < 32:
                    raise RuntimeError(
                        f"no valid foreground-bearing condition set for "
                        f"{record['sequence_name']} K={k} after retries"
                    )
                source_hw = tuple(int(value) for value in loaded["input"].shape[-2:])
                first_camera, _ = dataset_cameras(
                    loaded["condition_views"][:1], source_hw
                )
                first_rotation = first_camera[0, :3, :3].to(device)
                # Remove the metric/world gauge.  Both the partial input and
                # complete target are expressed in first-camera axes, then
                # normalized only by statistics observable from the partial.
                xyz_camera = xyz_native[active] @ first_rotation.T
                visible_camera = xyz_native[visible_mask] @ first_rotation.T
                partial = sample(visible_camera, 2048)
                center = partial.mean(0)
                radius = torch.linalg.vector_norm(
                    partial - center, dim=-1
                ).amax().clamp_min(1e-5)
                complete = spatial_sample(xyz_camera, 8192)
                pairs[k] = {
                    "partial": ((partial - center) / radius).cpu().pin_memory(),
                    "complete": ((complete - center) / radius).cpu().pin_memory(),
                    "visible_count": int(visible_mask.sum()),
                    "normalization_radius": float(radius),
                }
                del loaded, visibility
                torch.cuda.empty_cache()
        else:
            target = prepare_object(dataset.load(record), 8192).to(device)
            xyz = target[:, :3]
            for k in condition_counts:
                visible = xyz[visible_points(target, views, k)]
                partial = sample(visible, 2048)
                center = partial.mean(0)
                radius = torch.linalg.vector_norm(partial - center, dim=-1).amax().clamp_min(1e-5)
                pairs[k] = {
                    "partial": ((partial - center) / radius).cpu().pin_memory(),
                    "complete": ((xyz - center) / radius).cpu().pin_memory(),
                }
        cache[record["sequence_name"]] = pairs
        if (record_index + 1) % 10 == 0 or record_index + 1 == len(all_records):
            print(
                f"[cache {record_index+1}/{len(all_records)}] "
                f"elapsed={time.perf_counter()-cache_started:.1f}s", flush=True,
            )

    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), amsgrad=True,
    )
    maximum_steps = int(config["maximum_steps"])
    minimum_lr = float(config["minimum_learning_rate"])
    base_lr = float(config["learning_rate"])

    def factor(step):
        warmup = int(config["warmup_steps"])
        if step < warmup:
            return max(1e-3, (step + 1) / warmup)
        progress = min(1.0, (step - warmup) / max(1, maximum_steps - warmup))
        return minimum_lr / base_lr + (1 - minimum_lr / base_lr) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    trace = []; best = float("inf"); bad = 0; stopped_early = False

    def make_batch(records, step, training):
        batch_size = int(config["batch_size"]) if training else 1
        if training:
            epoch = (step * batch_size) // len(records)
            order = list(range(len(records)))
            random.Random(seed + epoch).shuffle(order)
            indices = [order[(step * batch_size + offset) % len(records)] for offset in range(batch_size)]
        else:
            indices = [step]
        partials = []; completes = []; ks = []
        for offset, index in enumerate(indices):
            k = condition_counts[(step * batch_size + offset) % len(condition_counts)] if training else condition_counts[0]
            pair = cache[records[index]["sequence_name"]][k]
            partials.append(pair["partial"]); completes.append(pair["complete"]); ks.append(k)
        return (
            torch.stack(partials).to(device, non_blocking=True),
            torch.stack(completes).to(device, non_blocking=True), ks,
        )

    @torch.no_grad()
    def validate(step):
        model.eval(); rows = []
        for record_index, record in enumerate(validation_records):
            for k in condition_counts:
                pair = cache[record["sequence_name"]][k]
                partial = pair["partial"][None].to(device, non_blocking=True)
                complete = pair["complete"][None].to(device, non_blocking=True)
                prediction = model(partial)[-1]
                loss = model.loss_func(prediction, complete)
                rows.append(float(loss))
            print(
                f"[val {record_index+1}/{len(validation_records)}] {record['sequence_name']} "
                f"loss={np.mean(rows[-len(condition_counts):]):.5f}", flush=True,
            )
        result = float(np.mean(rows))
        model.train()
        print(f"[validation-summary] step={step} chamfer_l1={result:.6f}", flush=True)
        return result

    started = time.perf_counter(); model.train()
    for step in range(maximum_steps):
        partial, complete, ks = make_batch(train_records, step, True)
        optimizer.zero_grad(set_to_none=True)
        outputs = model(partial)
        denoise, reconstruction = model.get_loss(outputs, complete, epoch=1)
        loss = reconstruction + float(config["denoise_weight"]) * denoise
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at step {step+1}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), float(config["gradient_clip"]))
        if not torch.isfinite(grad):
            raise FloatingPointError(f"non-finite gradient at step {step+1}")
        optimizer.step(); scheduler.step()
        row = {
            "step": step + 1, "loss": float(loss.detach()),
            "reconstruction": float(reconstruction.detach()),
            "denoise": float(denoise.detach()), "grad_norm": float(grad),
            "lr": float(optimizer.param_groups[0]["lr"]), "K": ks,
        }
        trace.append(row)
        print(
            f"[train {step+1}/{maximum_steps}] K={ks} loss={row['loss']:.5f} "
            f"recon={row['reconstruction']:.5f} denoise={row['denoise']:.5f} "
            f"grad={row['grad_norm']:.2f}", flush=True,
        )
        if (step + 1) % int(config["checkpoint_every"]) == 0:
            torch.save({"step": step+1, "model": model.state_dict(), "config": config}, args.output / "last.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
        if (step + 1) % int(config["validation_every"]) == 0 or step + 1 == maximum_steps:
            score = validate(step + 1)
            if score < best - float(config["early_stop_min_delta"]):
                best = score; bad = 0
                torch.save({"step": step+1, "model": model.state_dict(), "config": config, "score": score}, args.output / "best.pt")
            else:
                bad += 1
            if step + 1 >= int(config["minimum_steps"]) and bad >= int(config["early_stop_patience"]):
                stopped_early = True; break

    final_step = trace[-1]["step"]
    torch.save({"step": final_step, "model": model.state_dict(), "config": config}, args.output / "last.pt")
    (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")
    summary = {
        "completed": True, "steps": final_step, "stopped_early": stopped_early,
        "best_validation_chamfer_l1": best,
        "train_scenes": len(train_records), "validation_scenes": len(validation_records),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "peak_gpu_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "elapsed_seconds": time.perf_counter() - started,
        "pretrained_checkpoint_sha256": "66e22112aa43e74cd0716012201ea40bda0492e8163897e6e45102e86cb781b7",
        "visibility_mode": visibility_mode,
        "inference_camera_required": False,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
