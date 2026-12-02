#!/usr/bin/env python3
"""Train an oracle-centre, visibility-masked local Gaussian completion gate."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from evaluate_adapointr_teacher_centers import fibonacci_viewmats, visible_points
from teacher_masked_local_surface_completion import TeacherMaskedLocalSurfaceCompletion
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from train_teacher_local_surface_autoencoder import (
    build_groups, local_reconstruction_loss, render_loss,
)
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--warm-start", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke-only", action="store_true")
    return parser.parse_args()


def select_prediction(prediction, mask):
    result = {}
    for name in ("xyz", "log_scale", "opacity", "rgb", "quaternion"):
        grouped = prediction[f"{name}_grouped"][:, mask]
        result[f"{name}_grouped"] = grouped
        result[name] = grouped.reshape(1, -1, grouped.shape[-1])
    return result


def composite_prediction(prediction, target_grouped, visible):
    hidden = ~visible
    mapping = {
        "xyz": (0, 3), "log_scale": (3, 6), "opacity": (6, 7),
        "rgb": (7, 10), "quaternion": (10, 14),
    }
    result = {}
    for name, (start, end) in mapping.items():
        fixed = target_grouped[visible, :, start:end]
        generated = prediction[f"{name}_grouped"][0, hidden]
        joined = torch.cat((fixed, generated), dim=0)[None]
        result[f"{name}_grouped"] = joined
        result[name] = joined.reshape(1, -1, joined.shape[-1])
    return result


@torch.no_grad()
def build_cache(dataset, records, groups, slots, device):
    viewmats = fibonacci_viewmats(8, device)
    cache = {}
    started = time.time()
    for index, record in enumerate(records):
        target = prepare_object(dataset.load(record), groups * slots)
        if target is None:
            raise RuntimeError(f"invalid selected scene: {record['sequence_name']}")
        grouped = build_groups(target.to(device), groups, slots)
        flattened = grouped["target_grouped"].to(device).reshape(-1, 14)
        masks = {}
        for k in (1, 2, 4, 8):
            point_visible = visible_points(flattened, viewmats, k).reshape(groups, slots)
            masks[k] = point_visible.any(dim=-1).cpu().pin_memory()
        grouped["visible_masks"] = masks
        cache[record["sequence_name"]] = grouped
        if (index + 1) % 10 == 0 or index + 1 == len(records):
            print(f"[cache {index+1}/{len(records)}] elapsed={time.time()-started:.1f}s", flush=True)
    return cache


def move(row, device):
    return {
        "local_features": row["local_features"].to(device, non_blocking=True)[None],
        "centers": row["centers"].to(device, non_blocking=True)[None],
        "radii": row["radii"].to(device, non_blocking=True)[None],
        "target_grouped": row["target_grouped"].to(device, non_blocking=True),
        "target_full": row["target_full"].to(device, non_blocking=True),
    }


@torch.no_grad()
def validate(model, records, cache, config, device):
    model.eval()
    rows = []
    for record in records:
        sample = move(cache[record["sequence_name"]], device)
        for k in (1, 2, 4, 8):
            visible = cache[record["sequence_name"]]["visible_masks"][k].to(device)
            hidden = ~visible
            if not bool(hidden.any()):
                continue
            prediction = model(
                sample["local_features"], sample["centers"], sample["radii"],
                visible[None], k,
            )
            hidden_prediction = select_prediction(prediction, hidden)
            _, local_metrics = local_reconstruction_loss(
                hidden_prediction, sample["target_grouped"][hidden][None], config
            )
            composite = composite_prediction(prediction, sample["target_grouped"], visible)
            _, render_metrics = render_loss(composite, sample["target_full"], config)
            rows.append({"scene": record["sequence_name"], "K": k,
                         "visible_groups": int(visible.sum()), **local_metrics, **render_metrics})
    aggregate = {}
    for k in (1, 2, 4, 8):
        subset = [row for row in rows if row["K"] == k]
        aggregate[str(k)] = {
            name: float(np.mean([row[name] for row in subset]))
            for name, value in subset[0].items() if isinstance(value, (int, float)) and name != "K"
        }
    return aggregate, rows


def main():
    args = parse_args()
    config = json.loads(args.config.read_text())
    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    train_by_name = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    val_by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = [train_by_name[name] for name in selected["train"]]
    val_records = [val_by_name[name] for name in selected["validation"]]
    if args.smoke_only:
        train_records, val_records = train_records[:4], val_records[:2]
        config["maximum_steps"] = 2
        config["validation_every"] = 1
        config["render_every"] = 1
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    dataset = TeacherObjectDataset(
        args.uco3d_root, train_records + val_records,
        args.selection_run_dir / "frozen_protocol_subset_lists.json",
    )
    seed = int(config["seed"])
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    groups, slots = int(config["groups"]), int(config["slots_per_group"])
    cache = build_cache(dataset, train_records + val_records, groups, slots, device)

    model = TeacherMaskedLocalSurfaceCompletion(
        model_dim=int(config["model_dim"]), slots_per_group=slots,
        heads=int(config["heads"]), depth=int(config["depth"]),
    ).to(device)
    warm = torch.load(args.warm_start, map_location="cpu", weights_only=False)
    state = warm["model"]
    compatible = {name: value for name, value in state.items()
                  if name in model.state_dict() and model.state_dict()[name].shape == value.shape}
    missing, unexpected = model.load_state_dict(compatible, strict=False)
    print(f"[warm-start] loaded={len(compatible)} missing={missing} unexpected={unexpected}", flush=True)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]), amsgrad=True,
    )
    maximum_steps = int(config["maximum_steps"])
    warmup = int(config["warmup_steps"])
    minimum_ratio = float(config["minimum_learning_rate"]) / float(config["learning_rate"])

    def lr_factor(step):
        if step < warmup:
            return max((step + 1) / max(warmup, 1), 1e-3)
        progress = (step - warmup) / max(maximum_steps - warmup, 1)
        return minimum_ratio + (1 - minimum_ratio) * 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    trace, best_score, best = [], float("inf"), None
    started = time.time()
    for step in range(1, maximum_steps + 1):
        record = train_records[(step - 1) % len(train_records)]
        k = random.choice((1, 1, 2, 2, 4, 8))
        row = cache[record["sequence_name"]]
        sample = move(row, device)
        visible = row["visible_masks"][k].to(device)
        hidden = ~visible
        model.train()
        prediction = model(
            sample["local_features"], sample["centers"], sample["radii"], visible[None], k
        )
        hidden_prediction = select_prediction(prediction, hidden)
        loss, metrics = local_reconstruction_loss(
            hidden_prediction, sample["target_grouped"][hidden][None], config
        )
        if step % int(config["render_every"]) == 0:
            composite = composite_prediction(prediction, sample["target_grouped"], visible)
            render_value, render_metrics = render_loss(composite, sample["target_full"], config)
            loss = loss + render_value
            metrics.update(render_metrics)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0))
        if not math.isfinite(gradient) or not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite optimization at step {step}")
        optimizer.step(); scheduler.step()
        if step % 25 == 0 or step == 1:
            print(f"[train {step}/{maximum_steps}] scene={record['sequence_name']} K={k} "
                  f"loss={float(loss):.5f} hidden={int(hidden.sum())} grad={gradient:.3f}", flush=True)
        if step % int(config["validation_every"]) == 0 or step == maximum_steps:
            by_k, rows = validate(model, val_records, cache, config, device)
            score = float(np.mean([
                value["local_ot"] + value["render_rgb_object"] + (1 - value["soft_alpha_iou"])
                for value in by_k.values()
            ]))
            event = {"step": step, "score": score, "by_k": by_k}
            trace.append(event)
            print(f"[val {step}] score={score:.6f} by_k={json.dumps(by_k)}", flush=True)
            if score < best_score:
                best_score, best = score, event
                torch.save({"step": step, "model": model.state_dict(), "config": config,
                            "score": score, "by_k": by_k}, args.output / "best.pt")
            (args.output / "train_trace.json").write_text(json.dumps(trace, indent=2) + "\n")

    by_k, rows = validate(model, val_records, cache, config, device)
    torch.save({"step": maximum_steps, "model": model.state_dict(), "config": config,
                "by_k": by_k}, args.output / "last.pt")
    summary = {
        "method": "oracle_center_masked_local_surface_completion",
        "train_scenes": len(train_records), "validation_scenes": len(val_records),
        "best": best, "last_by_k": by_k,
        "parameters": sum(p.numel() for p in model.parameters()),
        "elapsed_seconds": time.time() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / 2**30,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (args.output / "paired_validation.json").write_text(json.dumps(rows, indent=2) + "\n")
    print("[complete] " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
