#!/usr/bin/env python3
"""Read-only checkpoint audit for the Teacher visibility-completion gate."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from train_teacher_visibility_completion import (
    FullSceneTeacherDataset,
    aggregate,
    compute_loss,
    flatten_metrics,
    prepare_case,
    stable_distance,
)
from uco3d_real_k_adapter import load_uco3d_protocol
from visibility_conditioned_teacher_transformer import (
    VisibilityConditionedTeacherTransformer,
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--uco3d-protocol-dir", type=Path, required=True)
    parser.add_argument("--checkpoints", nargs="+", default=["best_composite.pt", "last.pt"])
    return parser.parse_args()


def make_model(config, device):
    return VisibilityConditionedTeacherTransformer(
        point_dim=16,
        context_dim=4,
        model_dim=int(config["model_dim"]),
        latent_tokens=int(config["latent_tokens"]),
        heads=int(config["heads"]),
        encoder_depth=int(config["encoder_depth"]),
        decoder_depth=int(config["decoder_depth"]),
        object_roots=int(config["object_roots"]),
        background_roots=int(config["background_roots"]),
        children_per_root=int(config["children_per_root"]),
    ).to(device).eval()


def visible_only_metrics(sample, config, device):
    source = sample["source"]
    target = sample["target"]
    target_branch = sample["target_branch"]
    target_missing = sample["target_missing"]
    source_xyz = source[source[:, 14] > 0.5, :3].to(device)
    target_xyz = target[target_branch == 0, :3].to(device)
    missing = target_missing[target_branch == 0].to(device)
    pred_n = min(int(config.get("match_pred_points", len(source_xyz))), len(source_xyz))
    truth_n = min(int(config.get("match_target_points", len(target_xyz))), len(target_xyz))
    pred_pick = torch.linspace(0, len(source_xyz) - 1, pred_n, device=device).round().long()
    truth_pick = torch.linspace(0, len(target_xyz) - 1, truth_n, device=device).round().long()
    source_xyz = source_xyz[pred_pick]
    target_xyz = target_xyz[truth_pick]
    missing = missing[truth_pick]
    distance = stable_distance(source_xyz.float(), target_xyz.float())
    pred_nearest = distance.min(dim=1).values
    truth_nearest = distance.min(dim=0).values
    return {
        "object_chamfer": float(pred_nearest.mean() + truth_nearest.mean()),
        "object_coverage_p95": float(torch.quantile(truth_nearest, 0.95)),
        "object_missing_coverage_p95": (
            float(torch.quantile(truth_nearest[missing], 0.95)) if bool(missing.any()) else 0.0
        ),
    }


def group_rows(rows):
    output = {"aggregate": aggregate(rows), "by_k": {}, "by_policy": {}}
    for key, destination in (("k", "by_k"), ("policy", "by_policy")):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[key])].append(row)
        for value, group in groups.items():
            output[destination][value] = aggregate(group)
    return output


def group_baseline(rows):
    def mean_metrics(group):
        keys = ("object_chamfer", "object_coverage_p95", "object_missing_coverage_p95")
        return {key: float(np.mean([row[key] for row in group])) for key in keys}

    output = {"aggregate": mean_metrics(rows), "by_k": {}, "by_policy": {}}
    for key, destination in (("k", "by_k"), ("policy", "by_policy")):
        groups = defaultdict(list)
        for row in rows:
            groups[str(row[key])].append(row)
        output[destination] = {value: mean_metrics(group) for value, group in groups.items()}
    return output


def main():
    args = parse_args()
    config = json.loads((args.run / "config.json").read_text())
    protocol = load_uco3d_protocol(args.uco3d_protocol_dir)
    train_records = protocol["train_scenes"][: int(config["train_scenes"])]
    validation_records = protocol["validation_scenes"][: int(config["validation_scenes"])]
    dataset = FullSceneTeacherDataset(
        args.uco3d_root,
        train_records + validation_records,
        args.run / "frozen_protocol_subset_lists.json",
    )
    device = torch.device("cuda:0")
    cases = []
    baseline_rows = []
    for record in validation_records:
        for k in config["validation_condition_counts"]:
            for policy in ("clustered", "distributed"):
                sample = prepare_case(dataset, record, int(k), policy, config, device)
                if sample is None:
                    continue
                cases.append(sample)
                baseline_rows.append(
                    {
                        "scene": sample["scene"],
                        "k": sample["k"],
                        "policy": sample["policy"],
                        **visible_only_metrics(sample, config, device),
                    }
                )
    result = {
        "protocol": "40 train / 8 internal validation, exact frozen frames",
        "validation_cases": len(cases),
        "visible_only": {"rows": baseline_rows, **group_baseline(baseline_rows)},
        "checkpoints": {},
        "missing_cases": 8 * len(config["validation_condition_counts"]) * 2 - len(cases),
        "test_split_accessed": False,
        "test_used_for_tuning": False,
    }
    model = make_model(config, device)
    for checkpoint_name in args.checkpoints:
        checkpoint = torch.load(args.run / checkpoint_name, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model"])
        rows = []
        with torch.no_grad():
            for sample in cases:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, metrics = compute_loss(
                        model, sample, config, device, posterior=False, render_distill=True
                    )
                rows.append(
                    {
                        "step": int(checkpoint["step"]),
                        "scene": sample["scene"],
                        "k": sample["k"],
                        "policy": sample["policy"],
                        **flatten_metrics(metrics),
                    }
                )
        result["checkpoints"][checkpoint_name] = {
            "step": int(checkpoint["step"]),
            "rows": rows,
            **group_rows(rows),
        }
        print(
            f"[checkpoint] {checkpoint_name} step={checkpoint['step']} "
            f"obj_ch={result['checkpoints'][checkpoint_name]['aggregate']['object_chamfer']:.6f} "
            f"obj_missing={result['checkpoints'][checkpoint_name]['aggregate']['object_missing_coverage_p95']:.6f} "
            f"bg_ch={result['checkpoints'][checkpoint_name]['aggregate']['background_chamfer']:.6f}",
            flush=True,
        )
    output = args.run / "checkpoint_comparison.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(f"[complete] {output}", flush=True)


if __name__ == "__main__":
    main()
