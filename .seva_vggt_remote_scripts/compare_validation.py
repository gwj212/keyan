#!/usr/bin/env python3
import argparse
import json
from collections import defaultdict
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


def mean(values):
    return sum(values) / len(values) if values else float("nan")


def key(row):
    return row["scene"], int(row["target_view"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()

    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    b_rows = {key(row): row for row in baseline["rows"]}
    c_rows = {key(row): row for row in candidate["rows"]}
    common = sorted(b_rows.keys() & c_rows.keys())
    if len(common) != len(b_rows) or len(common) != len(c_rows):
        raise RuntimeError(
            f"row mismatch: baseline={len(b_rows)} candidate={len(c_rows)} common={len(common)}"
        )

    report = {
        "rows": len(common),
        "aggregate_delta": {
            metric: candidate["metrics"][metric] - baseline["metrics"][metric]
            for metric in METRICS
        },
        "by_condition_count": {},
        "empty_transitions": defaultdict(int),
        "worst_object_psnr": [],
        "worst_psnr": [],
    }

    by_k = defaultdict(list)
    paired = []
    for row_key in common:
        b = b_rows[row_key]
        c = c_rows[row_key]
        if int(b["condition_count"]) != int(c["condition_count"]):
            raise RuntimeError(f"condition-count mismatch for {row_key}")
        k = int(b["condition_count"])
        delta = {metric: c[metric] - b[metric] for metric in METRICS}
        item = {
            "scene": row_key[0],
            "target_view": row_key[1],
            "condition_count": k,
            "delta": delta,
        }
        by_k[k].append(item)
        paired.append(item)
        transition = f"{int(b['empty_view'])}->{int(c['empty_view'])}"
        report["empty_transitions"][transition] += 1

    for k, items in sorted(by_k.items()):
        report["by_condition_count"][str(k)] = {
            "views": len(items),
            "delta": {
                metric: mean([item["delta"][metric] for item in items])
                for metric in METRICS
            },
            "improved_views": {
                "psnr": sum(item["delta"]["psnr"] > 0 for item in items),
                "object_psnr": sum(item["delta"]["object_psnr"] > 0 for item in items),
                "depth_absrel": sum(item["delta"]["depth_absrel"] < 0 for item in items),
            },
        }

    report["empty_transitions"] = dict(report["empty_transitions"])
    for metric, output_key in (
        ("object_psnr", "worst_object_psnr"),
        ("psnr", "worst_psnr"),
    ):
        report[output_key] = sorted(
            paired, key=lambda item: item["delta"][metric]
        )[:10]

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
