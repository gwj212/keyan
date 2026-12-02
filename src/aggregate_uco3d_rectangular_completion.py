#!/usr/bin/env python3
"""Merge resumable rectangular-completion shards into canonical summaries."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--shards", type=int, default=2)
    return parser.parse_args()


def mean_dict(rows):
    if not rows:
        return {}
    keys = [key for key, value in rows[0].items() if isinstance(value, (int, float))]
    return {key: float(np.mean([row[key] for row in rows])) for key in keys}


def main():
    args = parse_args()
    rows = []
    for index in range(args.shards):
        path = args.root / f"shard{index}" / "rows.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        rows.extend(json.loads(line) for line in path.read_text().splitlines() if line.strip())
    rows.sort(key=lambda row: (row["scene"], row["condition_count"]))
    by_k = {}
    for k in sorted({int(row["condition_count"]) for row in rows}):
        selected = [row for row in rows if int(row["condition_count"]) == k]
        payload = {}
        for split in ("input", "target"):
            for variant in ("baseline", "candidate"):
                view_rows = [
                    view
                    for row in selected
                    for view in row[f"{split}_{variant}_views"]
                ]
                scene_rows = [row[f"{split}_{variant}_mean"] for row in selected]
                payload[f"{split}_{variant}_per_view"] = mean_dict(view_rows)
                payload[f"{split}_{variant}_per_scene"] = mean_dict(scene_rows)
        payload["infer_seconds"] = float(np.mean([row["infer_seconds"] for row in selected]))
        payload["render_metrics_seconds"] = float(
            np.mean([row["render_metrics_seconds"] for row in selected])
        )
        payload["peak_allocated_gib"] = float(
            max(row["peak_allocated_gib"] for row in selected)
        )
        by_k[f"k{k}"] = payload
    summary = {
        "protocol": "uco3d_native_rectangular_h518_w924_completion",
        "scene_count": len({row["scene"] for row in rows}),
        "job_count": len(rows),
        "condition_counts": sorted({int(row["condition_count"]) for row in rows}),
        "metrics": by_k,
        "test_split_accessed": False,
        "input_reconstruction_and_target_completion_reported_separately": True,
    }
    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "per_scene_metrics.json").write_text(json.dumps(rows, indent=2) + "\n")
    (args.root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
