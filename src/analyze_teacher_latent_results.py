#!/usr/bin/env python3
"""Compare random and Point-MAE-warm-start Teacher latent experiments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--random-validation", type=Path, required=True)
    parser.add_argument("--pointmae-validation", type=Path, required=True)
    parser.add_argument("--random-trace", type=Path, required=True)
    parser.add_argument("--pointmae-trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def rolling(values: np.ndarray, window: int = 100) -> np.ndarray:
    if values.size < window:
        return values
    kernel = np.ones(window) / window
    result = np.convolve(values, kernel, mode="valid")
    return np.concatenate((np.full(window - 1, np.nan), result))


def bootstrap_mean(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    samples = rng.choice(values, size=(10000, values.size), replace=True).mean(axis=1)
    return [float(np.quantile(samples, 0.025)), float(np.quantile(samples, 0.975))]


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    random_validation = json.loads(args.random_validation.read_text())
    point_validation = json.loads(args.pointmae_validation.read_text())
    random_rows = {row["scene"]: row for row in random_validation["rows"]}
    point_rows = {row["scene"]: row for row in point_validation["rows"]}
    scenes = sorted(random_rows.keys() & point_rows.keys())
    rng = np.random.default_rng(20261119)
    metrics = [
        "loss", "chamfer_l2", "teacher_coverage_p95", "scale_l1",
        "opacity_l1", "color_l1", "repulsion",
    ]
    paired = {}
    for metric in metrics:
        random_values = np.array([random_rows[scene][metric] for scene in scenes])
        point_values = np.array([point_rows[scene][metric] for scene in scenes])
        delta = point_values - random_values
        paired[metric] = {
            "random_mean": float(random_values.mean()),
            "pointmae_mean": float(point_values.mean()),
            "pointmae_minus_random": float(delta.mean()),
            "relative_change_percent": float(100.0 * delta.mean() / random_values.mean()),
            "pointmae_win_rate": float((delta < 0).mean()),
            "delta_bootstrap_95ci": bootstrap_mean(delta, rng),
        }
    chamfer_delta = {
        scene: point_rows[scene]["chamfer_l2"] - random_rows[scene]["chamfer_l2"]
        for scene in scenes
    }
    report = {
        "paired_scene_count": len(scenes),
        "metrics": paired,
        "best_pointmae_scenes": sorted(chamfer_delta.items(), key=lambda item: item[1])[:5],
        "worst_pointmae_scenes": sorted(chamfer_delta.items(), key=lambda item: item[1], reverse=True)[:5],
    }

    traces = {
        "Random init": json.loads(args.random_trace.read_text()),
        "Point-MAE warm start": json.loads(args.pointmae_trace.read_text()),
    }
    report["training_windows"] = {}
    for name, rows in traces.items():
        report["training_windows"][name] = {}
        for metric in ("loss", "chamfer_l2", "teacher_coverage_p95", "grad_norm"):
            values = np.array([row[metric] for row in rows], dtype=np.float64)
            report["training_windows"][name][metric] = {
                "first_500": float(values[:500].mean()),
                "last_500": float(values[-500:].mean()),
                "finite": bool(np.isfinite(values).all()),
            }
    (args.output / "comparison_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for name, rows in traces.items():
        steps = np.array([row["step"] for row in rows])
        for axis, metric, title in zip(
            axes,
            ("loss", "chamfer_l2", "teacher_coverage_p95"),
            ("Training objective", "Symmetric Chamfer", "Teacher coverage p95"),
        ):
            values = np.array([row[metric] for row in rows])
            axis.plot(steps, rolling(values), label=name, linewidth=1.5)
            axis.set_title(title)
            axis.set_xlabel("Training step")
            axis.grid(alpha=0.25)
    axes[0].set_ylabel("100-step moving mean")
    axes[0].legend()
    figure.tight_layout()
    figure.savefig(args.output / "training_curves.png", dpi=180)
    plt.close(figure)

    random_chamfer = np.array([random_rows[scene]["chamfer_l2"] for scene in scenes])
    point_chamfer = np.array([point_rows[scene]["chamfer_l2"] for scene in scenes])
    figure, axis = plt.subplots(figsize=(5.2, 5.0))
    axis.scatter(random_chamfer, point_chamfer, s=34, alpha=0.8)
    limit = max(float(random_chamfer.max()), float(point_chamfer.max())) * 1.05
    axis.plot([0, limit], [0, limit], "--", color="black", linewidth=1)
    axis.set_xlim(0, limit); axis.set_ylim(0, limit)
    axis.set_xlabel("Random-init validation Chamfer")
    axis.set_ylabel("Point-MAE validation Chamfer")
    axis.set_title("Paired internal validation (lower is better)")
    axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(args.output / "paired_chamfer.png", dpi=180)
    plt.close(figure)


if __name__ == "__main__":
    main()
