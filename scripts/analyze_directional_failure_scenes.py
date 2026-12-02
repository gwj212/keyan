#!/usr/bin/env python3
"""Summarize scene-level condition/target regressions for an internal eval.

This audit is intentionally read-only.  It reproduces the evaluator's balanced
validation ordering and never accepts a blind-test protocol.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", type=Path, default=Path("/root/genvggt360"))
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if "blind" in str(args.protocol_dir).lower() or "test" in str(args.protocol_dir).lower():
        raise ValueError("This audit only permits the train/validation protocol directory")

    sys.path[:0] = [
        str(args.project / "src"),
        "/root/vggt",
        str(args.project / "vendor/uco3d"),
    ]
    from train_anisotropic_real_k import balanced_validation_records
    from uco3d_real_k_adapter import load_uco3d_protocol

    protocol = load_uco3d_protocol(args.protocol_dir)
    records = balanced_validation_records(
        protocol["validation_scenes"], args.validation_scenes
    )
    paired = json.loads(args.paired.read_text())
    report: dict[str, object] = {
        "protocol": "internal_validation_only",
        "validation_scenes": len(records),
        "source": str(args.paired),
        "by_k": {},
    }
    for k in (1, 2, 4, 8):
        condition_base = paired["condition_rows"][f"baseline_k{k}"]
        condition_candidate = paired["condition_rows"][f"candidate_k{k}"]
        target_base = paired["rows"][f"baseline_k{k}"]
        target_candidate = paired["rows"][f"candidate_k{k}"]
        condition_per_scene = len(condition_base) // len(records)
        target_per_scene = len(target_base) // len(records)
        rows = []
        for index, record in enumerate(records):
            condition_delta = [
                condition_candidate[index * condition_per_scene + j]["psnr"]
                - condition_base[index * condition_per_scene + j]["psnr"]
                for j in range(condition_per_scene)
            ]
            target_delta = [
                target_candidate[index * target_per_scene + j]["psnr"]
                - target_base[index * target_per_scene + j]["psnr"]
                for j in range(target_per_scene)
            ]
            rows.append(
                {
                    "index": index,
                    "category": record["category"],
                    "sequence_name": record["sequence_name"],
                    "condition_psnr_delta_mean": statistics.mean(condition_delta),
                    "condition_psnr_delta_min": min(condition_delta),
                    "condition_psnr_delta_max": max(condition_delta),
                    "target_psnr_delta_mean": statistics.mean(target_delta),
                    "target_psnr_delta_min": min(target_delta),
                    "target_psnr_delta_max": max(target_delta),
                }
            )
        condition_means = [row["condition_psnr_delta_mean"] for row in rows]
        report["by_k"][str(k)] = {
            "negative_condition_scenes": sum(value < 0 for value in condition_means),
            "condition_scene_mean": statistics.mean(condition_means),
            "condition_scene_median": statistics.median(condition_means),
            "worst_condition_scenes": sorted(
                rows, key=lambda row: row["condition_psnr_delta_mean"]
            )[:10],
            "worst_target_scenes": sorted(
                rows, key=lambda row: row["target_psnr_delta_mean"]
            )[:10],
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["by_k"]["2"], indent=2))


if __name__ == "__main__":
    main()
