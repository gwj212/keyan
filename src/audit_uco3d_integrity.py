#!/usr/bin/env python3
"""Audit a frozen uCO3D protocol without decoding any media.

The blind split is treated as sealed: this script checks path existence and
file sizes only.  It never opens RGB, mask, point-cloud, or Gaussian content.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


SPLITS = ("train", "validation", "blind_test")
GAUSSIAN_FILES = (
    "meta.json",
    "means_l.png",
    "means_u.png",
    "scales.png",
    "quats.png",
    "opacities.png",
    "sh0.png",
    "shN.npz",
    "fg_mask.npz",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--protocol-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--download-log", type=Path)
    return parser.parse_args()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_split(protocol_dir: Path, split: str) -> list[dict]:
    path = protocol_dir / f"protocol_{split}.json"
    payload = json.loads(path.read_text())
    if payload.get("split") != split:
        raise ValueError(f"Unexpected split marker in {path}")
    return payload["records"]


def check_regular_file(path: Path) -> tuple[bool, int]:
    try:
        stat = path.stat()
    except FileNotFoundError:
        return False, 0
    return path.is_file() and stat.st_size > 0, stat.st_size


def audit_record(data_root: Path, record: dict) -> dict:
    paths = record["paths"]
    checks: dict[str, bool] = {}
    sizes: dict[str, int] = {}
    for name in (
        "rgb_video",
        "mask_video",
        "sparse_point_cloud",
        "segmented_point_cloud",
    ):
        ok, size = check_regular_file(data_root / paths[name])
        checks[name] = ok
        sizes[name] = size
    gaussian_root = data_root / paths["gaussian_splats"]
    gaussian_sizes = {}
    for filename in GAUSSIAN_FILES:
        ok, size = check_regular_file(gaussian_root / filename)
        checks[f"gaussian_splats/{filename}"] = ok
        gaussian_sizes[filename] = size
    selected_views = record["geometry_audit"].get("selected_frame_numbers", [])
    checks["twenty_unique_selected_views"] = (
        len(selected_views) == 20 and len(set(selected_views)) == 20
    )
    return {
        "complete": all(checks.values()),
        "failed_checks": sorted(name for name, ok in checks.items() if not ok),
        "sizes": {
            **sizes,
            "gaussian_splats": sum(gaussian_sizes.values()),
        },
    }


def log_summary(path: Path | None, expected_archives: int) -> dict:
    if path is None or not path.exists():
        return {"available": False}
    text = path.read_text(errors="replace")
    sha_checks = text.count("Checking SHA256 for ")
    unpacked = text.count("Unpacking dataset file ")
    lowered = text.lower()
    errors = [
        token
        for token in (
            "sha256 mismatch",
            "checksum mismatch",
            "traceback (most recent call last)",
            "no space left on device",
            "bad zip file",
        )
        if token in lowered
    ]
    return {
        "available": True,
        "expected_archives_plus_metadata": expected_archives + 1,
        "sha256_checks": sha_checks,
        "unpacked_archives": unpacked,
        "done_marker": "\nDone\n" in f"\n{text}\n",
        "errors": errors,
        "passed": (
            sha_checks == expected_archives + 1
            and unpacked == expected_archives + 1
            and "\nDone\n" in f"\n{text}\n"
            and not errors
        ),
    }


def main() -> None:
    args = parse_args()
    plan = json.loads((args.protocol_dir / "download_plan.json").read_text())
    split_records = {split: load_split(args.protocol_dir, split) for split in SPLITS}
    ids = {
        split: {record["sequence_name"] for record in records}
        for split, records in split_records.items()
    }
    leakage = any(
        ids[left] & ids[right]
        for left, right in (
            ("train", "validation"),
            ("train", "blind_test"),
            ("validation", "blind_test"),
        )
    )
    blind_hash = hashlib.sha256(
        "\n".join(sorted(ids["blind_test"])).encode("utf-8")
    ).hexdigest()

    split_reports = {}
    category_stats = {}
    all_missing = []
    for split, records in split_records.items():
        missing = []
        byte_totals: Counter[str] = Counter()
        for record in records:
            result = audit_record(args.data_root, record)
            byte_totals.update(result["sizes"])
            if not result["complete"]:
                missing.append(
                    {
                        "sequence_name": record["sequence_name"],
                        "failed_checks": result["failed_checks"],
                    }
                )
        all_missing.extend((split, item) for item in missing)
        split_reports[split] = {
            "records": len(records),
            "complete_records": len(records) - len(missing),
            "incomplete_records": len(missing),
            "byte_totals": dict(sorted(byte_totals.items())),
            "missing": missing,
        }
        category_stats[split] = {
            "sequence_count": len(records),
            "category_count": len({record["category"] for record in records}),
            "super_category_count": len(
                {record["super_category"] for record in records}
            ),
            "categories": dict(
                sorted(Counter(record["category"] for record in records).items())
            ),
            "super_categories": dict(
                sorted(
                    Counter(record["super_category"] for record in records).items()
                )
            ),
        }

    download = log_summary(args.download_log, int(plan["archive_count"]))
    report = {
        "protocol": "uco3d_vggt360_v1",
        "audit_mode": "path-and-size-only",
        "blind_media_opened": False,
        "expected_counts": {"train": 7700, "validation": 300, "blind_test": 300},
        "actual_counts": {split: len(records) for split, records in split_records.items()},
        "sequence_ids_disjoint": not leakage,
        "blind_ids_sha256": blind_hash,
        "download": download,
        "splits": split_reports,
        "passed": (
            not leakage
            and not all_missing
            and download.get("passed", False)
            and {split: len(records) for split, records in split_records.items()}
            == {"train": 7700, "validation": 300, "blind_test": 300}
        ),
    }
    write_json(args.output_dir / "integrity_report.json", report)
    write_json(
        args.output_dir / "category_stats.json",
        {
            "protocol": "uco3d_vggt360_v1",
            "blind_media_opened": False,
            "splits": category_stats,
        },
    )
    print(
        json.dumps(
            {
                "passed": report["passed"],
                "actual_counts": report["actual_counts"],
                "incomplete_records": {
                    split: data["incomplete_records"]
                    for split, data in split_reports.items()
                },
                "download": download,
                "blind_ids_sha256": blind_hash,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
