#!/usr/bin/env python3
"""Validate scene-oriented WebDataset shards without extracting them."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt.data.webdataset_scene import expand_shards, iter_tar_samples


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shards", required=True, help="Directory, glob, brace pattern, or shards.txt")
    parser.add_argument("--decode-samples", type=int, default=20)
    parser.add_argument("--verify-sha256", action="store_true")
    parser.add_argument("--min-views", type=int, default=5)
    parser.add_argument("--max-views", type=int, default=20)
    parser.add_argument("--expected-dataset")
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    shards = expand_shards(args.shards)
    expected_hashes = {}
    parents = {Path(path).parent for path in shards}
    if len(parents) == 1:
        summary_path = next(iter(parents)) / "dataset.json"
        if summary_path.exists():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            expected_hashes = {record["name"]: record.get("sha256") for record in summary.get("shards", [])}

    keys = set()
    samples = images = decoded = 0
    datasets = {}
    for shard in shards:
        path = Path(shard)
        if args.verify_sha256 and expected_hashes.get(path.name):
            actual = sha256_file(path)
            if actual != expected_hashes[path.name]:
                raise RuntimeError(f"SHA-256 mismatch: {path}")
        for sample in iter_tar_samples(shard):
            if sample["key"] in keys:
                raise RuntimeError(f"Duplicate sample key: {sample['key']}")
            keys.add(sample["key"])
            if int(sample["metadata"].get("num_views", len(sample["images"]))) != len(sample["images"]):
                raise RuntimeError(f"View-count mismatch: {sample['key']}")
            if len(sample["images"]) < args.min_views:
                raise RuntimeError(f"Too few views ({len(sample['images'])}): {sample['key']}")
            if args.max_views > 0 and len(sample["images"]) > args.max_views:
                raise RuntimeError(f"Too many views ({len(sample['images'])}): {sample['key']}")
            if args.expected_dataset and sample["dataset"] != args.expected_dataset:
                raise RuntimeError(
                    f"Dataset mismatch for {sample['key']}: {sample['dataset']} != {args.expected_dataset}"
                )
            samples += 1
            images += len(sample["images"])
            datasets[sample["dataset"]] = datasets.get(sample["dataset"], 0) + 1
            if decoded < args.decode_samples:
                for payload in sample["images"]:
                    with Image.open(io.BytesIO(payload)) as image:
                        image.verify()
                decoded += 1
    report = {
        "status": "pass",
        "shards": len(shards),
        "samples": samples,
        "images": images,
        "decoded_samples": decoded,
        "datasets": datasets,
        "sha256_verified": bool(args.verify_sha256),
        "min_views_required": args.min_views,
        "max_views_allowed": args.max_views,
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")


if __name__ == "__main__":
    main()
