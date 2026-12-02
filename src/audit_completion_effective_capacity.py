#!/usr/bin/env python3
"""Internal-only audit of effective completion capacity and projected overlap."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import train_visibility_complement_field as tv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--stage2a", type=Path, required=True)
    parser.add_argument("--field", type=Path, required=True)
    parser.add_argument("--uco3d-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=int, default=16)
    parser.add_argument("--condition-counts", type=int, nargs="+", default=[1, 2, 4, 8])
    return parser.parse_args()


def projected_capacity(
    completion: dict,
    extrinsics: torch.Tensor,
    intrinsics: torch.Tensor,
    valid_masks: torch.Tensor,
    size: int,
    threshold: float,
) -> list[dict]:
    xyz = completion["xyz"].float()
    opacity = completion["opacity"][:, 0].float()
    branch = completion["branch_id"]
    scaled = tv.scale_intrinsics(intrinsics, size)
    valid_masks = F.interpolate(
        valid_masks[:, None].float().to(xyz.device), (size, size), mode="nearest"
    )[:, 0] > 0.5
    rows = []
    for slot in range(len(extrinsics)):
        rotation = extrinsics[slot, :3, :3]
        translation = extrinsics[slot, :3, 3]
        camera = torch.einsum("ij,nj->ni", rotation, xyz) + translation
        z = camera[:, 2]
        u = scaled[slot, 0, 0] * camera[:, 0] / z.clamp_min(1e-5) + scaled[slot, 0, 2]
        v = scaled[slot, 1, 1] * camera[:, 1] / z.clamp_min(1e-5) + scaled[slot, 1, 2]
        px = u.round().long().clamp(0, size - 1)
        py = v.round().long().clamp(0, size - 1)
        in_bounds = (
            (z > 1e-4) & (u >= 0) & (u < size) & (v >= 0) & (v < size)
            & valid_masks[slot, py, px]
        )
        for branch_id, name in ((0, "object"), (1, "background")):
            selected = in_bounds & (branch == branch_id) & (opacity > threshold)
            count = int(selected.sum())
            if count:
                pixels = py[selected] * size + px[selected]
                unique, counts = torch.unique(pixels, return_counts=True)
                unique_count = int(len(unique))
                p95 = float(torch.quantile(counts.float(), 0.95))
            else:
                unique_count, p95 = 0, 0.0
            rows.append(
                {
                    "branch": name,
                    "projected_active_count": count,
                    "unique_pixels": unique_count,
                    "collision_rate": 1.0 - unique_count / max(count, 1),
                    "pixel_multiplicity_p95": p95,
                }
            )
    return rows


def summarize(rows: list[dict]) -> dict:
    result = {}
    for key in sorted(rows[0]) if rows else []:
        values = [row[key] for row in rows if isinstance(row[key], (int, float))]
        if values:
            result[key] = {
                "mean": float(np.mean(values)),
                "p05": float(np.quantile(values, 0.05)),
                "p50": float(np.quantile(values, 0.50)),
                "p95": float(np.quantile(values, 0.95)),
            }
    return result


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    config["condition_counts"] = [int(value) for value in args.condition_counts]
    protocol = tv.load_uco3d_protocol(args.protocol_dir)
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")
    records = tv.balanced_validation_records(
        protocol["validation_scenes"], int(args.validation_scenes)
    )
    tv.UCO3D_ADAPTER = tv.UCO3DRealKAdapter(
        args.uco3d_root, records, image_size=518, load_teacher_gaussians=False
    )
    device = torch.device("cuda:0")
    dtype = torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    model, field, _ = tv.load_model_and_field(
        SimpleNamespace(
            stage2a=args.stage2a,
            initial_field=args.field,
            initial_object_head=Path("/__unused__.pt"),
        ),
        config,
        device,
    )
    field.eval()
    size = int(config["render_size"])
    capacity_rows = []
    projection_rows = []
    metric_rows = []
    thresholds = (1e-5, 1e-4, 1e-3, 1e-2)
    for scene_index, record in enumerate(records):
        for k in args.condition_counts:
            sample = tv.load_sample(
                record, protocol, 400000 + scene_index, int(k), config, "distributed"
            )
            prediction, tokens = tv.forward_real_k(model, sample["input"], device, dtype)
            with torch.inference_mode():
                completion, missing, _, frame, raw = tv.decode_field(
                    field, prediction, tokens, sample, config
                )
                target_extrinsics, target_intrinsics, _ = tv.align_dataset_cameras(
                    prediction, sample, frame, device
                )
                baseline_general, baseline_values = tv.render_external(
                    prediction, sample, None, target_extrinsics, target_intrinsics, size
                )
                candidate_general, candidate_values = tv.render_external(
                    prediction, sample, completion, target_extrinsics, target_intrinsics, size
                )
                baseline_regions = tv.region_rows(baseline_values, sample, size)
                candidate_regions = tv.region_rows(candidate_values, sample, size)
                for target_index, (base_general, cand_general, base_region, cand_region) in enumerate(
                    zip(
                        baseline_general,
                        candidate_general,
                        baseline_regions,
                        candidate_regions,
                    )
                ):
                    base = {**base_general, **base_region}
                    cand = {**cand_general, **cand_region}
                    metric_rows.append(
                        {
                            "scene": record["scene"],
                            "k": int(k),
                            "target_index": target_index,
                            "baseline_psnr": base["psnr"],
                            "candidate_psnr": cand["psnr"],
                            "psnr_gain": cand["psnr"] - base["psnr"],
                            "baseline_object_psnr": base["object_psnr"],
                            "object_psnr_gain": cand["object_psnr"] - base["object_psnr"],
                            "baseline_background_psnr": base["background_psnr"],
                            "background_psnr_gain": cand["background_psnr"] - base["background_psnr"],
                        }
                    )
                for branch_id, name in ((0, "object"), (1, "background")):
                    selector = completion["branch_id"] == branch_id
                    raw_selector = raw["branch_id"] == branch_id
                    row = {
                        "scene": record["scene"],
                        "k": int(k),
                        "branch": name,
                        "proposal_count": int(selector.sum()),
                        "raw_opacity_mean": float(raw["opacity"][raw_selector].mean()),
                        "gated_opacity_mean": float(completion["opacity"][selector].mean()),
                        "gated_opacity_p95": float(torch.quantile(completion["opacity"][selector], 0.95)),
                        "missing_gate_mean": float(missing[selector].mean()),
                    }
                    for threshold in thresholds:
                        row[f"active_gt_{threshold:g}"] = int(
                            (completion["opacity"][selector, 0] > threshold).sum()
                        )
                    capacity_rows.append(row)
                for threshold in (1e-4, 1e-3, 1e-2):
                    for row in projected_capacity(
                        completion,
                        target_extrinsics,
                        target_intrinsics,
                        sample["target_valid"],
                        size,
                        threshold,
                    ):
                        projection_rows.append(
                            {
                                "scene": record["scene"],
                                "k": int(k),
                                "threshold": threshold,
                                **row,
                            }
                        )
            print(f"AUDIT {scene_index + 1}/{len(records)} {record['scene']} K={k}", flush=True)
            del sample, prediction, tokens, completion, raw
            torch.cuda.empty_cache()

    correlations = {}
    for k in args.condition_counts:
        selected = [row for row in metric_rows if row["k"] == int(k)]
        base = np.asarray([row["baseline_psnr"] for row in selected])
        gain = np.asarray([row["psnr_gain"] for row in selected])
        correlations[f"k{k}"] = {
            "baseline_psnr_vs_gain_pearson": float(np.corrcoef(base, gain)[0, 1]),
            "baseline_psnr_mean": float(base.mean()),
            "gain_mean": float(gain.mean()),
            "failure_gain_mean_baseline_below_7db": float(
                gain[base < 7.0].mean() if np.any(base < 7.0) else np.nan
            ),
            "failure_count_baseline_below_7db": int(np.sum(base < 7.0)),
        }
    grouped_capacity = {}
    for k in args.condition_counts:
        for branch in ("object", "background"):
            rows = [
                row for row in capacity_rows
                if row["k"] == int(k) and row["branch"] == branch
            ]
            grouped_capacity[f"k{k}_{branch}"] = summarize(rows)
    grouped_projection = {}
    for k in args.condition_counts:
        for branch in ("object", "background"):
            for threshold in (1e-4, 1e-3, 1e-2):
                rows = [
                    row for row in projection_rows
                    if row["k"] == int(k) and row["branch"] == branch
                    and row["threshold"] == threshold
                ]
                grouped_projection[f"k{k}_{branch}_gt_{threshold:g}"] = summarize(rows)
    result = {
        "audit": "completion_effective_capacity_internal_v1",
        "internal_only": True,
        "test_split_accessed": False,
        "test_used_for_tuning": False,
        "validation_scenes": len(records),
        "condition_counts": [int(value) for value in args.condition_counts],
        "proposal_count_nominal": int(config["object_query_count"] + config["background_query_count"]),
        "capacity": grouped_capacity,
        "projection": grouped_projection,
        "baseline_failure_correlations": correlations,
        "metric_rows": metric_rows,
        "capacity_rows": capacity_rows,
        "projection_rows": projection_rows,
    }
    (args.output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=True) + "\n")


if __name__ == "__main__":
    main()
