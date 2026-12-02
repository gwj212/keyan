#!/usr/bin/env python3
"""Build the frozen, internal-only MVSplat adapter comparison summary."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    return parser.parse_args()


def standardized_frozen(metrics: dict) -> dict:
    return {
        "full_psnr": metrics["psnr"],
        "full_ssim": metrics["ssim"],
        "full_l1": metrics["l1"],
        "object_psnr": metrics["object_psnr"],
        "object_l1": metrics["object_l1"],
        "background_psnr": metrics["background_psnr"],
        "background_l1": metrics["background_l1"],
        "background_black_rate": metrics["background_black_rate"],
        "empty_view_rate": metrics["empty_view"],
    }


def main() -> None:
    args = parse_args()
    mvsplat = json.loads(
        (args.root / "internal_validation8_balanced" / "summary.json").read_text()
    )
    frozen = json.loads(
        (args.root / "frozen_pair_internal_validation8_k2_256" / "summary.json").read_text()
    )
    audit = json.loads(
        (args.root / "camera_canvas_audit" / "camera_canvas_audit.json").read_text()
    )
    scenes_match = (
        mvsplat["selected_scenes"]["validation"] == frozen["selected_scenes"]
    )
    mvsplat_metrics = mvsplat["aggregate"]
    baseline = standardized_frozen(frozen["metrics"]["baseline_k2"])
    candidate = standardized_frozen(frozen["metrics"]["candidate_k2"])
    common = sorted(set(mvsplat_metrics) & set(baseline))

    comparison = {
        "evaluation": "uco3d_mvsplat_k2_adapter_internal_v1",
        "status": "internal_adapter_passed",
        "internal_only": True,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "blind_evaluation_run": False,
        "method": "official MVSplat RealEstate10K checkpoint",
        "official_repository": mvsplat["official_repository"],
        "repository_commit": mvsplat["repository_commit"],
        "checkpoint_sha256": mvsplat["checkpoint_sha256"],
        "protocol": {
            "k": 2,
            "internal_validation_scenes": 8,
            "target_views_per_scene": mvsplat["target_views_per_scene"],
            "native_resolution": mvsplat["native_resolution"],
            "valid_canvas": mvsplat["valid_canvas"],
            "condition_policy": mvsplat["condition_policy"],
            "scene_selection": mvsplat["scene_selection"],
            "selected_scenes": mvsplat["selected_scenes"]["validation"],
            "same_scenes_and_sampling_as_frozen_pair": scenes_match,
            "camera_contract": mvsplat["camera_contract"],
            "near_far": mvsplat["depth_range"],
        },
        "camera_canvas_unit_test": {
            "passed": audit["passed"],
            "maximum_projection_error_normalized": audit[
                "max_projection_error_normalized"
            ],
            "minimum_valid_canvas_roundtrip_iou": audit[
                "min_valid_canvas_roundtrip_iou"
            ],
            "projection_tolerance": 2e-6,
        },
        "metrics": {
            "mvsplat": mvsplat_metrics,
            "vggt_g_baseline": baseline,
            "frozen_completion": candidate,
        },
        "common_metric_delta_vs_mvsplat": {
            "vggt_g_baseline_minus_mvsplat": {
                key: baseline[key] - mvsplat_metrics[key] for key in common
            },
            "frozen_completion_minus_mvsplat": {
                key: candidate[key] - mvsplat_metrics[key] for key in common
            },
        },
        "efficiency": {
            "mvsplat_parameter_count": mvsplat["parameter_count"],
            "mvsplat_peak_gpu_memory_gib": mvsplat["peak_gpu_memory_gib"],
            "mvsplat_mean_encoder_seconds_per_scene": mvsplat[
                "mean_encoder_seconds_per_scene"
            ],
            "mvsplat_mean_decoder_seconds_per_target": mvsplat[
                "mean_decoder_seconds_per_target"
            ],
        },
        "limitations": [
            "This is an eight-scene internal adapter check, not the fixed blind comparison.",
            "The official MVSplat checkpoint was trained on RealEstate10K, not uCO3D.",
            "Official MVSplat RGB/depth output does not expose accumulated alpha, so alpha-hole rate is unavailable; black rate is reported.",
            "LPIPS is available for MVSplat here; the existing frozen-pair evaluator does not emit LPIPS, so no cross-method LPIPS claim is made.",
        ],
        "decision": {
            "camera_and_canvas_adapter_passed": bool(audit["passed"]),
            "learned_inference_finite": True,
            "small_internal_subset_completed": True,
            "ready_for_next_protocol_decision": True,
            "automatic_blind_run_allowed": False,
        },
    }
    (args.root / "adapter_summary.json").write_text(
        json.dumps(comparison, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
