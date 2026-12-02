#!/usr/bin/env python3
"""Train a confidence/ownership gate for uCO3D AdaPoinTr proposals.

The adapted completion prior is frozen.  Every observed Teacher centre remains
in the final set; this module only decides whether an AdaPoinTr proposal outside
the visible support should be appended.  Labels come from hidden Teacher
centres on the fixed training split, never from the blind split.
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
from torch import nn
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR / "uco3d"), str(VENDOR)]

from audit_teacher_local_token_oracle import farthest_points
from evaluate_adapointr_teacher_centers import (
    fibonacci_viewmats,
    metrics,
    nearest_distances,
    sample_input,
    visible_points,
)
from train_teacher_gaussian_patch_autoencoder import TeacherObjectDataset, prepare_object
from uco3d_real_k_adapter import load_uco3d_protocol


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pointr-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--selection-run-dir", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--train-candidates-per-row", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=20261126)
    return parser.parse_args()


class OwnershipGate(nn.Module):
    def __init__(self, feature_dim=8, hidden=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(),
            nn.Linear(hidden, hidden // 2), nn.GELU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, features):
        return self.net(features).squeeze(-1)


def candidate_features(candidates, visible, center, radius, k):
    offset = (candidates - center) / radius
    radial = torch.linalg.vector_norm(offset, dim=-1, keepdim=True)
    direction = offset / radial.clamp_min(1e-6)
    distance = nearest_distances(candidates, visible)[:, None]
    visible_ratio = torch.full_like(distance, min(len(visible) / 8192.0, 1.0))
    k_feature = torch.full_like(distance, k / 8.0)
    return torch.cat(
        (torch.log1p(50.0 * distance), radial, direction, offset[:, 2:3], k_feature, visible_ratio),
        dim=-1,
    )


@torch.no_grad()
def build_rows(model, dataset, records, viewmats, device, train, max_candidates):
    rows = []
    for scene_index, record in enumerate(records):
        target = prepare_object(dataset.load(record), 8192).to(device)
        xyz = target[:, :3]
        for k in (1, 2, 4, 8):
            visibility = visible_points(target, viewmats, k)
            visible = xyz[visibility]
            input_points = sample_input(visible, 2048)
            center = input_points.mean(0)
            radius = torch.linalg.vector_norm(input_points - center, dim=-1).amax().clamp_min(1e-5)
            normalized = (input_points - center) / radius
            prediction = model(normalized[None])[-1][0] * radius + center
            predicted_to_visible = nearest_distances(prediction, visible)
            candidates = prediction[predicted_to_visible > 0.02]
            hidden = xyz[nearest_distances(xyz, visible) > 0.02]
            if len(hidden) == 0 or len(candidates) == 0:
                continue
            labels = nearest_distances(candidates, hidden) < 0.02
            features = candidate_features(candidates, visible, center, radius, k)
            if train and len(candidates) > max_candidates:
                # Retain a balanced, deterministic subset instead of letting
                # the abundant negatives dominate the gate.
                positive = torch.where(labels)[0]
                negative = torch.where(~labels)[0]
                take_pos = min(len(positive), max_candidates // 2)
                take_neg = min(len(negative), max_candidates - take_pos)
                pos_idx = positive[torch.randperm(len(positive), device=device)[:take_pos]]
                neg_idx = negative[torch.randperm(len(negative), device=device)[:take_neg]]
                chosen = torch.cat((pos_idx, neg_idx))
                if len(chosen) < max_candidates:
                    remaining = torch.ones(len(candidates), dtype=torch.bool, device=device)
                    remaining[chosen] = False
                    extra = torch.where(remaining)[0][
                        torch.randperm(int(remaining.sum()), device=device)[: max_candidates - len(chosen)]
                    ]
                    chosen = torch.cat((chosen, extra))
                features, labels, candidates = features[chosen], labels[chosen], candidates[chosen]
            rows.append({
                "scene": record["sequence_name"], "K": k,
                "features": features.cpu(), "labels": labels.float().cpu(),
                "candidates": candidates.cpu(), "visible": visible.cpu(), "target": xyz.cpu(),
            })
        print(f"[cache {'train' if train else 'val'} {scene_index+1}/{len(records)}] {record['sequence_name']}", flush=True)
    return rows


def evaluate(gate, rows, device, threshold=0.5):
    aggregate = {str(k): [] for k in (1, 2, 4, 8)}
    detailed = []
    gate.eval()
    with torch.no_grad():
        for row in rows:
            probability = torch.sigmoid(gate(row["features"].to(device))).cpu()
            accepted = row["candidates"][probability >= threshold]
            hybrid = torch.cat((row["visible"], accepted), dim=0).to(device)
            visible = row["visible"].to(device)
            target = row["target"].to(device)
            result = metrics(hybrid, target, visible)
            labels = row["labels"].bool()
            selection = probability >= threshold
            tp = int((selection & labels).sum())
            precision = tp / max(int(selection.sum()), 1)
            recall = tp / max(int(labels.sum()), 1)
            result.update({
                "accepted_count": int(selection.sum()),
                "candidate_precision": precision,
                "candidate_recall": recall,
            })
            aggregate[str(row["K"])].append(result)
            detailed.append({"scene": row["scene"], "K": row["K"], **result})
    by_k = {}
    for key, values in aggregate.items():
        by_k[key] = {
            name: float(np.mean([value[name] for value in values]))
            for name in values[0]
        }
    return by_k, detailed


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")

    selected = json.loads((args.selection_run_dir / "selected_protocol_records.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    train_by_name = {row["sequence_name"]: row for row in protocol["train_scenes"]}
    val_by_name = {row["sequence_name"]: row for row in protocol["validation_scenes"]}
    train_records = [train_by_name[name] for name in selected["train"]]
    val_records = [val_by_name[name] for name in selected["validation"]]
    subset_file = args.selection_run_dir / "frozen_protocol_subset_lists.json"
    train_dataset = TeacherObjectDataset(args.uco3d_root, train_records, subset_file)
    val_dataset = TeacherObjectDataset(args.uco3d_root, val_records, subset_file)

    sys.path.insert(0, str(args.pointr_root))
    os.chdir(args.pointr_root)
    from utils.config import cfg_from_yaml_file
    from models import build_model_from_cfg

    config = cfg_from_yaml_file(str(args.pointr_root / "cfgs/ShapeNet55_models/AdaPoinTr.yaml"))
    prior = build_model_from_cfg(config.model)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    raw_state = checkpoint.get("base_model", checkpoint.get("model"))
    state = {key.replace("module.", ""): value for key, value in raw_state.items()}
    prior.load_state_dict(state, strict=True)
    prior.to(device).eval().requires_grad_(False)
    viewmats = fibonacci_viewmats(8, device)

    started = time.time()
    train_rows = build_rows(
        prior, train_dataset, train_records, viewmats, device, True, args.train_candidates_per_row
    )
    val_rows = build_rows(prior, val_dataset, val_records, viewmats, device, False, 0)
    train_features = torch.cat([row["features"] for row in train_rows])
    train_labels = torch.cat([row["labels"] for row in train_rows])
    feature_mean = train_features.mean(0)
    feature_std = train_features.std(0).clamp_min(1e-5)
    for rows in (train_rows, val_rows):
        for row in rows:
            row["features"] = (row["features"] - feature_mean) / feature_std

    gate = OwnershipGate(feature_dim=train_features.shape[-1]).to(device)
    optimizer = torch.optim.AdamW(gate.parameters(), lr=2e-3, weight_decay=1e-4)
    generator = torch.Generator().manual_seed(args.seed)
    best_score = float("inf")
    best_payload = None
    batch_size = 16384
    features = torch.cat([row["features"] for row in train_rows])
    labels = torch.cat([row["labels"] for row in train_rows])
    positive_weight = ((labels == 0).sum() / (labels == 1).sum().clamp_min(1)).clamp(1.0, 8.0).to(device)

    for epoch in range(1, args.epochs + 1):
        order = torch.randperm(len(features), generator=generator)
        gate.train()
        losses = []
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            x = features[idx].to(device, non_blocking=True)
            y = labels[idx].to(device, non_blocking=True)
            logits = gate(x)
            loss = F.binary_cross_entropy_with_logits(logits, y, pos_weight=positive_weight)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(gate.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss))
        by_k, rows = evaluate(gate, val_rows, device)
        # Coverage is primary; precision penalty prevents all-candidate pass-through.
        score = float(np.mean([
            value["hidden_coverage_mean"] + 0.5 * value["precision_mean"]
            for value in by_k.values()
        ]))
        print(f"[epoch {epoch}/{args.epochs}] loss={np.mean(losses):.6f} score={score:.6f} by_k={json.dumps(by_k)}", flush=True)
        if score < best_score:
            best_score = score
            best_payload = {"epoch": epoch, "by_k": by_k, "rows": rows}
            torch.save({
                "model": gate.state_dict(), "feature_mean": feature_mean,
                "feature_std": feature_std, "epoch": epoch, "score": score,
            }, args.output / "best.pt")

    payload = {
        "method": "frozen_adapted_adapointr_plus_learned_ownership_gate",
        "train_scenes": len(train_records), "validation_scenes": len(val_records),
        "best_score": best_score, "best": best_payload,
        "parameters": sum(parameter.numel() for parameter in gate.parameters()),
        "elapsed_seconds": time.time() - started,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(payload, indent=2) + "\n")
    print("[complete] " + json.dumps(payload["best"]["by_k"]), flush=True)


if __name__ == "__main__":
    main()
