#!/usr/bin/env python3
"""Summarize paired native-rectangle completion results and rank visual cases."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


METRICS = {
    "psnr": 1.0,
    "ssim": 1.0,
    "lpips": -1.0,
    "l1": -1.0,
    "object_psnr": 1.0,
    "object_l1": -1.0,
}


def stats(values):
    value = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(value.mean()),
        "std": float(value.std()),
        "q10": float(np.quantile(value, 0.10)),
        "median": float(np.median(value)),
        "q90": float(np.quantile(value, 0.90)),
        "min": float(value.min()),
        "max": float(value.max()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    rows = json.loads((args.root / "per_scene_metrics.json").read_text())
    result = {"scene_count": len({row["scene"] for row in rows}), "by_k": {}}
    for k in (1, 4, 8):
        selected = [row for row in rows if int(row["condition_count"]) == k]
        block = {"scene_count": len(selected), "metrics": {}, "rankings": {}}
        for split in ("input", "target"):
            block["metrics"][split] = {}
            for metric, direction in METRICS.items():
                baseline = np.asarray([
                    row[f"{split}_baseline_mean"][metric] for row in selected
                ])
                candidate = np.asarray([
                    row[f"{split}_candidate_mean"][metric] for row in selected
                ])
                delta = candidate - baseline
                block["metrics"][split][metric] = {
                    "baseline": stats(baseline),
                    "candidate": stats(candidate),
                    "delta": stats(delta),
                    "improved_fraction": float(np.mean(delta * direction > 0.0)),
                }
        target_base = np.asarray([
            row["target_baseline_mean"]["psnr"] for row in selected
        ])
        target_candidate = np.asarray([
            row["target_candidate_mean"]["psnr"] for row in selected
        ])
        target_delta = target_candidate - target_base
        ranking_indices = {
            "best_absolute": int(np.argmax(target_candidate)),
            "best_gain": int(np.argmax(target_delta)),
            "median_gain": int(np.argsort(target_delta)[len(target_delta) // 2]),
            "worst_gain": int(np.argmin(target_delta)),
            "worst_absolute": int(np.argmin(target_candidate)),
        }
        for name, index in ranking_indices.items():
            row = selected[index]
            block["rankings"][name] = {
                "scene": row["scene"],
                "baseline_psnr": float(target_base[index]),
                "candidate_psnr": float(target_candidate[index]),
                "delta_psnr": float(target_delta[index]),
                "alignment": row["alignment"],
            }
        block["input_psnr_regression_over_0p05_fraction"] = float(np.mean(
            np.asarray([
                row["input_candidate_mean"]["psnr"]
                - row["input_baseline_mean"]["psnr"]
                for row in selected
            ]) < -0.05
        ))
        block["target_all_core_metrics_improved_fraction"] = float(np.mean([
            row["target_candidate_mean"]["psnr"] > row["target_baseline_mean"]["psnr"]
            and row["target_candidate_mean"]["ssim"] > row["target_baseline_mean"]["ssim"]
            and row["target_candidate_mean"]["lpips"] < row["target_baseline_mean"]["lpips"]
            and row["target_candidate_mean"]["l1"] < row["target_baseline_mean"]["l1"]
            for row in selected
        ]))
        block["gaussians"] = {}
        for variant in ("base_gaussians", "candidate_gaussians"):
            block["gaussians"][variant] = {
                "count": stats([row[variant]["gaussian_count"] for row in selected]),
                "effective_opacity_ratio_0p01": stats([
                    row[variant]["effective_opacity_ratio_0p01"] for row in selected
                ]),
                "effective_opacity_ratio_0p05": stats([
                    row[variant]["effective_opacity_ratio_0p05"] for row in selected
                ]),
                "opacity_mean": stats([row[variant]["opacity_mean"] for row in selected]),
                "bbox_extent_mean": np.asarray([
                    row[variant]["bbox_extent"] for row in selected
                ]).mean(axis=0).tolist(),
                "scale_mean": np.asarray([
                    row[variant]["scale_mean"] for row in selected
                ]).mean(axis=0).tolist(),
            }
        block["completion_gaussian_count"] = stats([
            row["candidate_gaussians"]["gaussian_count"]
            - row["base_gaussians"]["gaussian_count"]
            for row in selected
        ])
        block["alignment"] = {
            key: stats([row["alignment"][key] for row in selected])
            for key in (
                "similarity_scale",
                "condition_centre_alignment_error",
                "condition_rotation_alignment_deg",
                "object_centre_alignment_error",
            )
        }
        result["by_k"][f"k{k}"] = block
    output = args.root / "analysis_v17.json"
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
