#!/usr/bin/env python3
"""Evaluate frozen P3 support/visibility ablations on internal validation data."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import torch

from completion_head import (
    ObjectFrame,
    estimate_anisotropic_frame,
    predicted_foreground_probability,
)
from gaussian_render_helpers import aggregate, gate_projected_visibility
from train_anisotropic_real_k import (
    align_dataset_cameras,
    forward_real_k,
    load_model_and_head,
    load_real_sample,
    render_condition_metrics,
    render_external,
)
from co3d_geometry_helpers import balanced_validation_records


PROJECT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT / "configs/anisotropic_real7700.json",
    )
    parser.add_argument(
        "--protocol", type=Path,
        default=Path("/root/genvggt360/legacy/co3d_protocol.json"),
    )
    parser.add_argument(
        "--stage2a", type=Path,
        default=Path(
            "/root/genvggt360/outputs/stage2a_full_v4/best.pt"
        ),
    )
    parser.add_argument(
        "--initial-head", type=Path,
        default=PROJECT / "outputs/p3_anisotropic_real7700_v2/completion_head.pt",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=int, default=30)
    return parser.parse_args()


def metric_delta(candidate, baseline):
    return {
        key: candidate[key] - baseline[key]
        for key in ("psnr", "ssim", "l1", "object_psnr", "object_l1", "empty_view")
    }


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")

    seed = int(config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    records = balanced_validation_records(
        list(protocol["validation_scenes"]), int(args.validation_scenes)
    )
    device = torch.device("cuda:0")
    dtype = (
        torch.bfloat16
        if torch.cuda.get_device_capability(device)[0] >= 8
        else torch.float16
    )
    model, head = load_model_and_head(args, config, device)
    head.eval()
    rows = defaultdict(list)
    diagnostics = []
    counts = [int(value) for value in config["condition_counts"]]
    variants = (
        "baseline",
        "isotropic_soft_visibility",
        "pca_ellipsoid_raw",
        "pca_soft_visibility",
        "full_local_scale",
    )

    for scene_index, record in enumerate(records):
        for k in counts:
            sample = load_real_sample(
                record, protocol, 300000 + scene_index, k, config, "distributed"
            )
            prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
            with torch.inference_mode():
                foreground = predicted_foreground_probability(
                    prediction, sample["valid"], k
                )
                pca_frame = estimate_anisotropic_frame(
                    prediction, foreground, sample["valid"], k
                )
                isotropic_frame = ObjectFrame(
                    centre=pca_frame.centre,
                    radius=pca_frame.radius,
                    base_scale=pca_frame.base_scale,
                )
                raw_isotropic = head(tokens[:, :k], isotropic_frame)
                raw_pca = head(tokens[:, :k], pca_frame)
                isotropic_soft, isotropic_gate = gate_projected_visibility(
                    raw_isotropic, prediction, sample, isotropic_frame, k,
                    silhouette_margin_px=int(config["silhouette_margin_px"]),
                    scale_cap_ratio=float(config["local_scale_cap_ratio"]),
                    foreground_probability=foreground,
                )
                pca_soft, pca_gate = gate_projected_visibility(
                    raw_pca, prediction, sample, pca_frame, k,
                    silhouette_margin_px=int(config["silhouette_margin_px"]),
                    scale_cap_ratio=None,
                    foreground_probability=foreground,
                )
                full, full_gate = gate_projected_visibility(
                    raw_pca, prediction, sample, pca_frame, k,
                    silhouette_margin_px=int(config["silhouette_margin_px"]),
                    scale_cap_ratio=float(config["local_scale_cap_ratio"]),
                    foreground_probability=foreground,
                )
                target_extrinsics, target_intrinsics, alignment = (
                    align_dataset_cameras(prediction, sample, pca_frame, device)
                )
                payloads = {
                    "baseline": None,
                    "isotropic_soft_visibility": isotropic_soft,
                    "pca_ellipsoid_raw": raw_pca,
                    "pca_soft_visibility": pca_soft,
                    "full_local_scale": full,
                }
                for variant, payload in payloads.items():
                    target_rows, _ = render_external(
                        prediction, sample, payload, target_extrinsics,
                        target_intrinsics, int(config["render_size"]),
                    )
                    condition_rows = render_condition_metrics(
                        prediction, sample, payload, int(config["render_size"])
                    )
                    for split, split_rows in (
                        ("target", target_rows),
                        ("condition", condition_rows),
                    ):
                        for row in split_rows:
                            rows[(variant, split, k)].append({
                                **row,
                                "scene": record["scene"],
                                "condition_count": k,
                                "variant": variant,
                                "split": split,
                            })
                diagnostics.append({
                    "scene": record["scene"],
                    "condition_count": k,
                    "foreground_mean": float(foreground.mean()),
                    "isotropic_gate_mean": float(isotropic_gate.mean()),
                    "pca_gate_mean": float(pca_gate.mean()),
                    "full_gate_mean": float(full_gate.mean()),
                    "frame_radius": float(pca_frame.radius),
                    "frame_extents": [float(value) for value in pca_frame.extents],
                    **alignment,
                })
            print(
                f"ABLATE {scene_index + 1}/{len(records)} "
                f"{record['scene']} K={k}",
                flush=True,
            )
            del prediction, sample, raw_isotropic, raw_pca
            torch.cuda.empty_cache()

        if (scene_index + 1) % 5 == 0:
            partial = {
                "completed_scenes": scene_index + 1,
                "test_split_accessed": False,
                "diagnostics": diagnostics,
            }
            (args.output / "progress.json").write_text(
                json.dumps(partial, indent=2) + "\n"
            )

    metrics = {
        f"{variant}_{split}_k{k}": aggregate(rows[(variant, split, k)])
        for variant in variants
        for split in ("target", "condition")
        for k in counts
    }
    deltas = {}
    for variant in variants[1:]:
        for split in ("target", "condition"):
            for k in counts:
                deltas[f"{variant}_{split}_k{k}"] = metric_delta(
                    metrics[f"{variant}_{split}_k{k}"],
                    metrics[f"baseline_{split}_k{k}"],
                )
    result = {
        "validation_scenes": len(records),
        "condition_counts": counts,
        "variants": list(variants),
        "metrics": metrics,
        "deltas": deltas,
        "diagnostics": diagnostics,
        "rows": {
            f"{variant}_{split}_k{k}": value
            for (variant, split, k), value in rows.items()
        },
        "frozen_head": str(args.initial_head),
        "real_input_only": True,
        "mvgen_instantiated": False,
        "oracle_mask_used_for_frame_or_gate": False,
        "test_split_accessed": False,
    }
    (args.output / "support_ablation.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    summary = {
        "validation_scenes": len(records),
        "deltas": deltas,
        "test_split_accessed": False,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY " + json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
