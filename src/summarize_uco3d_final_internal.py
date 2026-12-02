#!/usr/bin/env python3
"""Build the frozen internal-validation ablation and efficiency summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


KS = (1, 2, 4, 8)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--full", type=Path, required=True)
    parser.add_argument("--ablations", type=Path, required=True)
    parser.add_argument("--no-dssim", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def compact(summary: dict) -> dict:
    result = {}
    for k in KS:
        target = summary["validation_deltas"][f"k{k}"]
        condition = summary["validation_deltas"][f"condition_k{k}"]
        result[f"k{k}"] = {
            "target": {
                key: target[key]
                for key in (
                    "psnr", "ssim", "l1", "object_psnr", "object_l1",
                    "background_psnr", "background_l1",
                    "background_black_rate", "empty_view",
                )
                if key in target
            },
            "input": {
                key: condition[key]
                for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1")
                if key in condition
            },
        }
    return result


def main() -> None:
    args = parse_args()
    full_summary = load(args.full / "summary.json")
    no_dssim_summary = load(args.no_dssim / "summary.json")
    variants = {"full": compact(full_summary), "no_dssim": compact(no_dssim_summary)}
    for name in (
        "no_completion", "object_only", "background_only",
        "no_visibility_gate", "no_k_adaptive_background_opacity",
    ):
        variants[name] = compact(load(args.ablations / name / "summary.json"))

    trace = load(args.full / "train_trace.json")
    config = load(args.full / "resolved_config.json")
    train_seconds = float(trace[-1]["elapsed_seconds"])
    total_seconds = float(full_summary["elapsed_seconds"])
    evaluation_seconds = total_seconds - train_seconds
    scene_k_count = int(full_summary["validation_scenes"]) * len(KS)
    target_views = int(config["target_views"])
    result = {
        "status": "frozen_internal_summary",
        "split": "internal_validation",
        "validation_scenes": int(full_summary["validation_scenes"]),
        "condition_counts": list(KS),
        "valid_canvas": True,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "variants": variants,
        "complexity": {
            "trainable_parameters": int(full_summary["trainable_parameters"]),
            "completion_gaussian_proposals": int(config["object_query_count"])
            + int(config["background_query_count"]),
            "object_gaussian_proposals": int(config["object_query_count"]),
            "background_gaussian_proposals": int(config["background_query_count"]),
            "peak_allocated_gib": float(full_summary["peak_allocated_gib"]),
            "training_seconds": train_seconds,
            "training_seconds_per_step": train_seconds / int(full_summary["train_steps"]),
            "paired_evaluation_seconds": evaluation_seconds,
            "paired_evaluation_seconds_per_scene_k": evaluation_seconds / scene_k_count,
            "paired_evaluation_seconds_per_target_view": (
                evaluation_seconds / (scene_k_count * target_views)
            ),
            "target_views_per_scene_k": target_views,
            "timing_scope": (
                "end-to-end VGGT-G forward, baseline and candidate rendering, "
                "input-view metrics, and target metrics"
            ),
        },
        "frozen_conclusions": {
            "visibility_gate": "required to prevent severe input-view regression",
            "k_adaptive_background_opacity": "retained to protect K=1 inputs",
            "object_branch": "dominant target contribution at K=1/2",
            "background_branch": "material target contribution at K=4/8",
            "dssim": "small consistent SSIM benefit; not the source of PSNR gain",
            "post_blind_tuning_allowed": False,
        },
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "internal_final_summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(json.dumps(result["complexity"], indent=2))


if __name__ == "__main__":
    main()
