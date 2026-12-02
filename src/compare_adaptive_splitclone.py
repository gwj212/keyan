#!/usr/bin/env python3
"""Compare an internal adaptive split/clone pilot with the frozen accepted field."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np


def aggregate_rows(rows: list[dict], keys: tuple[str, ...]) -> dict[str, float]:
    """Aggregate exactly the paired rows used by the smaller pilot.

    The frozen 7700-scene run stores all 300 internal-validation scenes while
    mechanism pilots intentionally evaluate the first 30 scenes.  Comparing
    the pre-aggregated metrics would therefore mix two different populations.
    """
    return {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in keys
    }


def paired_frozen_metrics(
    frozen: dict,
    adaptive: dict,
    row_key: str,
    metric_key: str,
    keys: tuple[str, ...],
) -> tuple[dict[str, float], dict[str, float]]:
    old_rows = frozen[row_key][metric_key]
    new_rows = adaptive[row_key][metric_key]
    if len(old_rows) < len(new_rows):
        raise ValueError(
            f"Frozen rows shorter than adaptive rows for {row_key}/{metric_key}: "
            f"{len(old_rows)} < {len(new_rows)}"
        )
    old_rows = old_rows[: len(new_rows)]

    # The evaluator is deterministic and stores rows in sequence/target order.
    # Verify alignment through the no-completion baseline before comparing the
    # candidate fields; a mismatch must fail rather than silently mix scenes.
    baseline_key = metric_key.replace("candidate", "baseline", 1)
    frozen_baseline = frozen[row_key][baseline_key][: len(new_rows)]
    adaptive_baseline = adaptive[row_key][baseline_key]
    for index, (old_base, new_base) in enumerate(zip(frozen_baseline, adaptive_baseline)):
        if not np.isclose(float(old_base["psnr"]), float(new_base["psnr"]), atol=1e-6):
            raise ValueError(
                f"Validation row alignment failed at {row_key}/{metric_key}[{index}]"
            )
    return aggregate_rows(old_rows, keys), aggregate_rows(new_rows, keys)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frozen-paired", type=Path, required=True)
    parser.add_argument("--adaptive-dir", type=Path, required=True)
    return parser.parse_args()


def mean_window(trace: list[dict], key: str, start: bool, width: int = 50) -> float:
    rows = trace[:width] if start else trace[-width:]
    values = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
    return float(np.mean(values)) if values else float("nan")


def main() -> None:
    args = parse_args()
    frozen = json.loads(args.frozen_paired.read_text())
    adaptive = json.loads((args.adaptive_dir / "paired_validation.json").read_text())
    trace = json.loads((args.adaptive_dir / "train_trace.json").read_text())
    keys = (
        "psnr",
        "ssim",
        "l1",
        "object_psnr",
        "object_l1",
        "background_psnr",
        "background_l1",
        "background_black_rate",
        "empty_view",
    )
    deltas = {}
    condition_deltas = {}
    for k in (1, 2, 4, 8):
        old, new = paired_frozen_metrics(
            frozen,
            adaptive,
            "rows",
            f"candidate_k{k}",
            keys,
        )
        deltas[f"k{k}"] = {key: new[key] - old[key] for key in keys}
        condition_keys = ("psnr", "ssim", "l1", "object_psnr", "object_l1")
        old_condition, new_condition = paired_frozen_metrics(
            frozen,
            adaptive,
            "condition_rows",
            f"candidate_k{k}",
            condition_keys,
        )
        condition_deltas[f"k{k}"] = {
            key: new_condition[key] - old_condition[key]
            for key in condition_keys
        }
    psnr = np.asarray([deltas[f"k{k}"]["psnr"] for k in (1, 2, 4, 8)])
    object_psnr = np.asarray(
        [deltas[f"k{k}"]["object_psnr"] for k in (1, 2, 4, 8)]
    )
    background_psnr = np.asarray(
        [deltas[f"k{k}"]["background_psnr"] for k in (1, 2, 4, 8)]
    )
    input_psnr = np.asarray(
        [condition_deltas[f"k{k}"]["psnr"] for k in (1, 2, 4, 8)]
    )
    gate = {
        "mean_target_psnr_gain_at_least_0.05db": bool(psnr.mean() >= 0.05),
        "no_target_k_regresses_more_than_0.02db": bool(psnr.min() >= -0.02),
        "object_psnr_nonnegative_on_average": bool(object_psnr.mean() >= 0.0),
        "background_psnr_nonnegative_on_average": bool(background_psnr.mean() >= 0.0),
        "no_input_k_regresses_more_than_0.02db_vs_frozen": bool(input_psnr.min() >= -0.02),
    }
    result = {
        "comparison": "adaptive_splitclone_vs_frozen_internal_v1",
        "internal_only": True,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "paired_validation_scenes": len(
            adaptive["condition_rows"]["candidate_k1"]
        ),
        "paired_metric_delta_adaptive_minus_frozen": deltas,
        "condition_metric_delta_adaptive_minus_frozen": condition_deltas,
        "aggregate": {
            "target_psnr_mean_delta": float(psnr.mean()),
            "object_psnr_mean_delta": float(object_psnr.mean()),
            "background_psnr_mean_delta": float(background_psnr.mean()),
            "input_psnr_worst_delta": float(input_psnr.min()),
        },
        "training_mechanism": {
            "child_split_score_first50": mean_window(trace, "child_split_score", True),
            "child_split_score_last50": mean_window(trace, "child_split_score", False),
            "child_active_opacity_first50": mean_window(trace, "child_active_opacity", True),
            "child_active_opacity_last50": mean_window(trace, "child_active_opacity", False),
            "grad_norm_last50": mean_window(trace, "grad_norm", False),
            "object_coverage_first50": mean_window(trace, "object_coverage", True),
            "object_coverage_last50": mean_window(trace, "object_coverage", False),
            "background_coverage_first50": mean_window(trace, "background_coverage", True),
            "background_coverage_last50": mean_window(trace, "background_coverage", False),
        },
        "predeclared_scale_gate": gate,
        "scale_gate_passed": all(gate.values()),
        "next_step_if_failed": (
            "Do not increase child count further. Diagnose anchor placement and learn residual surface/ray proposals."
        ),
        "next_step_if_passed": (
            "Run a larger internal-only joint fine-tune with learned pruning and matched count/control ablation."
        ),
    }
    (args.adaptive_dir / "adaptive_comparison.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
