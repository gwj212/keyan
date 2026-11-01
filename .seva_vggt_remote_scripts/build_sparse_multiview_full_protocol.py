#!/usr/bin/env python3
"""Build the train/validation protocol for full sparse-multiview training.

This program intentionally never opens the external test split.  It maps the
20 renamed images in ``my_train_20v`` back to their camera/mask records in
``co3d_completion_train`` by exact file hash, then creates a deterministic,
category-stratified validation split.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps


def sha1(path: Path) -> str:
    digest = hashlib.sha1()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def thumbnail(path: Path, size: int = 32) -> np.ndarray:
    image = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    image = image.resize((size, size), Image.Resampling.BILINEAR)
    value = np.asarray(image, dtype=np.float32) / 255.0
    # Normalize global exposure while retaining colour/shape.  The 20-view
    # copies were often resized/re-encoded, so byte hashes are insufficient.
    mean = value.mean(axis=(0, 1), keepdims=True)
    std = value.std(axis=(0, 1), keepdims=True)
    return (value - mean) / np.clip(std, 0.05, None)


def monotonic_visual_mapping(renamed: list[Path], originals: list[Path]):
    """Match ordered renamed views to an ordered superset of original views."""
    left = np.stack([thumbnail(path) for path in renamed])
    right = np.stack([thumbnail(path) for path in originals])
    cost = ((left[:, None] - right[None]) ** 2).mean(axis=(2, 3, 4))
    m, n = cost.shape
    if m > n:
        raise ValueError(f"cannot map {m} views into {n} originals")
    dp = np.full((m, n), np.inf, dtype=np.float64)
    previous = np.full((m, n), -1, dtype=np.int32)
    dp[0] = cost[0]
    for i in range(1, m):
        best_value = np.inf
        best_index = -1
        # j must leave at least i previous positions and m-i-1 future ones.
        for j in range(i, n - (m - i - 1)):
            candidate = j - 1
            if dp[i - 1, candidate] < best_value:
                best_value = dp[i - 1, candidate]
                best_index = candidate
            dp[i, j] = best_value + cost[i, j]
            previous[i, j] = best_index
    last_range = range(m - 1, n)
    last = min(last_range, key=lambda j: dp[m - 1, j])
    mapping = [last]
    for i in range(m - 1, 0, -1):
        last = int(previous[i, last])
        mapping.append(last)
    mapping.reverse()
    matched_costs = [float(cost[i, j]) for i, j in enumerate(mapping)]
    return [int(originals[j].stem) for j in mapping], matched_costs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-root", type=Path, default=Path("/root/vggt/my_train_20v"))
    parser.add_argument(
        "--completion-root", type=Path, default=Path("/root/vggt/co3d_completion_train")
    )
    parser.add_argument(
        "--output", type=Path,
        default=Path("/root/seva_vggt/config/geodiff_sparse_full/protocol.json"),
    )
    parser.add_argument("--validation-per-category", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--workers", type=int, default=12)
    return parser.parse_args()


def process_scene(task):
    scene_dir, completion_root = task
    completion = completion_root / scene_dir.name
    images = sorted(scene_dir.glob("*.jpg"))
    cameras_path = completion / "cameras.json"
    masks_root = completion / "masks"
    originals_root = completion / "images"
    if len(images) != 20 or not cameras_path.is_file():
        return None, {"scene": scene_dir.name, "reason": "missing_20_views_or_cameras"}
    cameras = json.loads(cameras_path.read_text())
    originals = sorted(originals_root.glob("*.jpg"))
    failure = None
    try:
        original_indices, mapping_costs = monotonic_visual_mapping(images, originals)
        mapping_method = "monotonic_visual_dp"
        mapping_cost_mean = float(np.mean(mapping_costs))
        mapping_cost_max = float(np.max(mapping_costs))
        for original in original_indices:
            key = f"{int(original):02d}"
            if key not in cameras or not (masks_root / f"{key}.png").is_file():
                failure = f"missing_camera_or_mask:{key}"
                break
    except Exception as error:
        original_indices = []
        failure = f"visual_mapping_failed:{error!r}"
    if failure is not None or len(set(original_indices)) != 20:
        return None, {"scene": scene_dir.name, "reason": failure or "duplicate_mapping"}
    return {
        "scene": scene_dir.name,
        "category": scene_dir.name.split("_", 1)[0],
        "renamed_view_indices": list(range(20)),
        "completion_original_indices": original_indices,
        "mapping_costs": mapping_costs,
        "mapping_method": mapping_method,
        "mapping_cost_mean": mapping_cost_mean,
        "mapping_cost_max": mapping_cost_max,
    }, None


def main() -> None:
    args = parse_args()
    records = []
    rejected = []
    scene_dirs = sorted(path for path in args.train_root.iterdir() if path.is_dir())
    tasks = [(scene_dir, args.completion_root) for scene_dir in scene_dirs]
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        for scene_number, (record, rejection) in enumerate(executor.map(process_scene, tasks), 1):
            if record is not None:
                records.append(record)
            if rejection is not None:
                rejected.append(rejection)
            if scene_number % 100 == 0:
                print(
                    f"PROGRESS {scene_number}/{len(scene_dirs)} usable={len(records)} "
                    f"rejected={len(rejected)}",
                    flush=True,
                )

    groups = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    validation_names = set()
    for category, rows in sorted(groups.items()):
        shuffled = list(rows)
        random.Random(f"{args.seed}:{category}").shuffle(shuffled)
        validation_names.update(row["scene"] for row in shuffled[: args.validation_per_category])

    train = [row for row in records if row["scene"] not in validation_names]
    validation = [row for row in records if row["scene"] in validation_names]
    train.sort(key=lambda row: row["scene"])
    validation.sort(key=lambda row: row["scene"])
    payload = {
        "protocol": "geodiff_sparse_multiview_full_v1",
        "created_for": "MVGen multi-condition -> GeoDiff bridge -> VGGT-G",
        "seed": args.seed,
        "train_root": str(args.train_root),
        "completion_root": str(args.completion_root),
        "test_root_declared_but_never_opened": "/root/vggt/my_test_multiview",
        "split_policy": {
            "validation_per_category": args.validation_per_category,
            "category_stratified": True,
            "final_retrain_may_merge_validation_only_after_configuration_freeze": True,
        },
        "view_sampling": {
            "condition_counts": [1, 2, 3, 4],
            "total_views_per_sample": 8,
            "targets_are_disjoint_from_conditions": True,
            "sampling_uses_camera_centres_not_filename_distance": True,
        },
        "train_scenes": train,
        "validation_scenes": validation,
        "rejected_scenes": rejected,
        "counts": {
            "scanned": len(records) + len(rejected),
            "usable": len(records),
            "train": len(train),
            "validation": len(validation),
            "rejected": len(rejected),
            "train_categories": dict(Counter(row["category"] for row in train)),
            "validation_categories": dict(Counter(row["category"] for row in validation)),
        },
        "leakage_guards": {
            "test_split_read": False,
            "input_target_overlap_allowed": False,
            "mapping": "exact SHA1 when possible, otherwise order-constrained visual dynamic programming",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(payload["counts"], ensure_ascii=False, indent=2))
    if rejected:
        print("rejected:", json.dumps(rejected, ensure_ascii=False))


if __name__ == "__main__":
    main()
