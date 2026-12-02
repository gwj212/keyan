#!/usr/bin/env python3
"""Internal-only frozen VGGT depth comparison between P3 and P4 heads."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from completion_head import (
    ObjectCompletionHead,
    ObjectFrame,
    estimate_anisotropic_frame,
    predicted_foreground_probability,
)
from evaluate_blind30_depth_proxy import depth_metrics, depth_tensor
from gaussian_render_helpers import gate_projected_visibility
from train_anisotropic_real_k import (
    align_dataset_cameras,
    forward_real_k,
    load_model_and_head,
    load_real_sample,
    render_external,
)
from co3d_geometry_helpers import balanced_validation_records


PROJECT = Path(__file__).resolve().parents[1]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", type=Path,
        default=PROJECT / "configs/isotropic_depth_distill40.json",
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
    parser.add_argument("--initial-head", dest="p3_head", type=Path, required=True)
    parser.add_argument("--p4-head", type=Path, required=True)
    parser.add_argument("--validation-scenes", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def forward_depth_images(model, images, device, dtype):
    with torch.inference_mode(), torch.autocast("cuda", dtype=dtype):
        prediction = model(images[None].to(device))
    depth = depth_tensor(prediction).cpu()
    del prediction
    torch.cuda.empty_cache()
    return depth


def summarize(rows, method, k):
    subset = [
        row for row in rows
        if row["method"] == method and row["condition_count"] == k
    ]
    return {
        key: float(np.nanmean([row[key] for row in subset]))
        for key in ("absrel", "rmse", "rmse_norm", "delta1", "valid_coverage")
    } | {"views": len(subset)}


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    config = json.loads(args.config.read_text())
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("leakage_guards", {}).get("test_split_read") is not False:
        raise RuntimeError("external test split is not certified sealed")
    records = balanced_validation_records(
        list(protocol["validation_scenes"]), int(args.validation_scenes)
    )
    device = torch.device("cuda:0")
    dtype = (
        torch.bfloat16
        if torch.cuda.get_device_capability(device)[0] >= 8
        else torch.float16
    )
    # load_model_and_head expects args.initial_head; keep this evaluator's CLI
    # explicit while presenting the same attribute to the shared loader.
    args.initial_head = args.p3_head
    model, p3_head = load_model_and_head(args, config, device)
    p3_head.eval()
    p4_head = ObjectCompletionHead(
        token_dim=2048,
        query_dim=int(config["query_dim"]),
        query_count=int(config["query_count"]),
    ).to(device)
    p4_head.load_state_dict(torch.load(args.p4_head, map_location="cpu")["head"])
    p4_head.eval()

    rows = []
    counts = [1, 2, 4, 8]
    for scene_index, record in enumerate(records):
        for k in counts:
            sample = load_real_sample(
                record, protocol, 500000 + scene_index, k, config, "distributed"
            )
            prediction, tokens = forward_real_k(model, sample["input"], device, dtype)
            with torch.inference_mode():
                foreground = predicted_foreground_probability(
                    prediction, sample["valid"], k
                )
                pca = estimate_anisotropic_frame(
                    prediction, foreground, sample["valid"], k
                )
                frame = ObjectFrame(
                    centre=pca.centre,
                    radius=pca.radius,
                    base_scale=pca.base_scale,
                )
                target_extrinsics, target_intrinsics, _ = align_dataset_cameras(
                    prediction, sample, frame, device
                )
                rendered = {}
                for method, head in (("p3", p3_head), ("p4", p4_head)):
                    raw = head(tokens[:, :k], frame)
                    completion, _ = gate_projected_visibility(
                        raw, prediction, sample, frame, k,
                        silhouette_margin_px=int(config["silhouette_margin_px"]),
                        scale_cap_ratio=float(config["local_scale_cap_ratio"]),
                        foreground_probability=foreground,
                    )
                    _, values = render_external(
                        prediction, sample, completion, target_extrinsics,
                        target_intrinsics, 518,
                    )
                    rendered[method] = torch.stack([value[2] for value in values])
            teacher = forward_depth_images(
                model, sample["target_gt"], device, dtype
            )
            for method, images in rendered.items():
                depth = forward_depth_images(model, images, device, dtype)
                for slot in range(len(depth)):
                    row = {
                        "scene": record["scene"],
                        "category": record["category"],
                        "condition_count": k,
                        "slot": slot,
                        "method": method,
                    }
                    row.update(depth_metrics(
                        depth[slot], teacher[slot], sample["target_mask"][slot].cpu()
                    ))
                    rows.append(row)
            print(
                f"INTERNAL_DEPTH {scene_index + 1}/{len(records)} "
                f"{record['scene']} K={k}",
                flush=True,
            )
            del prediction, sample, rendered
            torch.cuda.empty_cache()

    metrics, deltas = {}, {}
    for k in counts:
        metrics[f"p3_k{k}"] = summarize(rows, "p3", k)
        metrics[f"p4_k{k}"] = summarize(rows, "p4", k)
        deltas[f"p4_minus_p3_k{k}"] = {
            key: metrics[f"p4_k{k}"][key] - metrics[f"p3_k{k}"][key]
            for key in ("absrel", "rmse", "rmse_norm", "delta1", "valid_coverage")
        }
    result = {
        "protocol": "internal validation only; frozen VGGT depth proxy",
        "validation_scenes": len(records),
        "metrics": metrics,
        "deltas": deltas,
        "rows": rows,
        "test_split_accessed": False,
    }
    (args.output / "internal_depth_p3_p4.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    (args.output / "summary.json").write_text(
        json.dumps({"metrics": metrics, "deltas": deltas}, indent=2) + "\n"
    )
    print("SUMMARY " + json.dumps({"metrics": metrics, "deltas": deltas}), flush=True)


if __name__ == "__main__":
    main()
