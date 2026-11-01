#!/usr/bin/env python3
import argparse
import itertools
import json
import math
from pathlib import Path


METRICS = (
    "psnr",
    "ssim",
    "l1",
    "object_psnr",
    "object_l1",
    "empty_view",
    "depth_absrel",
    "depth_bad20",
    "depth_silog",
)
HIGHER = {"psnr", "ssim", "object_psnr"}


def row_key(row):
    return row["scene"], int(row["target_view"])


def aggregate(rows):
    result = {}
    for metric in METRICS:
        values = [float(row[metric]) for row in rows if math.isfinite(float(row[metric]))]
        result[metric] = sum(values) / len(values)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    b_rows = {row_key(row): row for row in baseline["rows"]}
    c_rows = {row_key(row): row for row in candidate["rows"]}
    if b_rows.keys() != c_rows.keys():
        raise RuntimeError("paired rows do not match")
    base_metrics = aggregate(list(b_rows.values()))
    reports = []
    for mask in itertools.product((False, True), repeat=4):
        enabled = {index + 1 for index, active in enumerate(mask) if active}
        selected = [
            c_rows[key] if int(b_rows[key]["condition_count"]) in enabled else b_rows[key]
            for key in sorted(b_rows)
        ]
        metrics = aggregate(selected)
        delta = {metric: metrics[metric] - base_metrics[metric] for metric in METRICS}
        regressions = [
            metric for metric, value in delta.items()
            if (metric in HIGHER and value < 0) or (metric not in HIGHER and value > 0)
        ]
        reports.append(
            {
                "candidate_for_k": sorted(enabled),
                "metrics": metrics,
                "delta": delta,
                "strict_regressions": regressions,
            }
        )
    reports.sort(
        key=lambda row: (
            len(row["strict_regressions"]),
            -row["delta"]["psnr"],
            -row["delta"]["object_psnr"],
        )
    )
    print(json.dumps(reports, indent=2))


if __name__ == "__main__":
    main()
