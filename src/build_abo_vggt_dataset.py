#!/usr/bin/env python3
"""Build a leakage-safe 7.7k/203/30 VGGT-G split from ABO renders.

The official 223 GB archive stores 30 random upper-hemisphere Blender views
for 7,953 products.  Twenty camera-distributed views are decoded directly
from the ZIP, so the full archive never needs a second extracted copy.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import zipfile

import cv2
import numpy as np


ARCHIVE_PREFIX = "home/achleshwar/amazon_iccv21/ABO_RELEASE/"
_ARCHIVE = None
_ARGS = None


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--listings-root", type=Path)
    parser.add_argument("--views", type=int, default=20)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--train-scenes", type=int, default=7700)
    parser.add_argument("--validation-scenes", type=int, default=203)
    parser.add_argument("--test-scenes", type=int, default=30)
    parser.add_argument("--min-coverage-deg", type=float, default=300.0)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261104)
    parser.add_argument("--audit-only", action="store_true")
    return parser.parse_args()


def stable_rank(value: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{value}".encode()).hexdigest()


def load_product_types(listings_root: Path | None, object_ids):
    if listings_root is None:
        return {object_id: "abo_product" for object_id in object_ids}
    base_to_objects = {}
    for object_id in object_ids:
        base_to_objects.setdefault(object_id.split("_", 1)[0], []).append(object_id)
    votes = {object_id: Counter() for object_id in object_ids}
    for path in sorted(listings_root.rglob("*.json.gz")):
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                model_id = row.get("3dmodel_id")
                if model_id not in base_to_objects:
                    continue
                values = row.get("product_type") or []
                category = next(
                    (str(value.get("value", "")).strip().lower() for value in values
                     if str(value.get("value", "")).strip()),
                    "abo_product",
                )
                for object_id in base_to_objects[model_id]:
                    votes[object_id][category] += 1
    return {
        object_id: (counter.most_common(1)[0][0] if counter else "abo_product")
        for object_id, counter in votes.items()
    }


def discover_objects(archive: zipfile.ZipFile):
    png_counts = {}
    transforms = set()
    for info in archive.infolist():
        name = info.filename
        if not name.startswith(ARCHIVE_PREFIX):
            continue
        relative = name[len(ARCHIVE_PREFIX):]
        if "/" not in relative:
            continue
        object_id, leaf = relative.split("/", 1)
        if not object_id or "/" in leaf.rstrip("/"):
            continue
        if leaf == "transforms.json":
            transforms.add(object_id)
        elif leaf.lower().endswith(".png"):
            png_counts[object_id] = png_counts.get(object_id, 0) + 1
    complete = sorted(
        object_id for object_id in transforms if png_counts.get(object_id) == 30
    )
    return complete, {
        "objects_with_transforms": len(transforms),
        "objects_with_images": len(png_counts),
        "complete_30_view_objects": len(complete),
        "incomplete_objects": sorted((set(png_counts) | transforms) - set(complete)),
    }


def frame_index(frame: dict) -> int:
    return int(Path(frame["file_path"]).name.rsplit("_", 1)[-1])


def camera_directions(frames):
    centres = np.asarray([frame["transform_matrix"] for frame in frames], np.float64)[:, :3, 3]
    directions = centres / np.linalg.norm(centres, axis=1, keepdims=True).clip(1e-8)
    return directions


def coverage_preserving_views(directions: np.ndarray, count: int):
    """Remove azimuth-redundant views while preserving the complete orbit."""
    azimuth = np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2 * np.pi)
    chosen = list(range(len(directions)))
    while len(chosen) > count:
        candidates = []
        for remove in chosen:
            retained = [index for index in chosen if index != remove]
            angles = np.sort(azimuth[retained])
            largest_gap = float(np.diff(np.r_[angles, angles[0] + 2 * np.pi]).max())
            candidates.append((largest_gap, remove))
        _, removed = min(candidates)
        chosen.remove(removed)
    return sorted(chosen, key=lambda index: azimuth[index])


def horizontal_coverage(directions: np.ndarray) -> float:
    azimuth = np.sort(np.mod(np.arctan2(directions[:, 1], directions[:, 0]), 2 * np.pi))
    gaps = np.diff(np.r_[azimuth, azimuth[0] + 2 * np.pi])
    return math.degrees(2 * np.pi - float(gaps.max()))


def opengl_c2w_to_opencv_w2c(value):
    c2w = np.asarray(value, np.float64)
    convention = np.diag([1.0, -1.0, -1.0, 1.0])
    return np.linalg.inv(c2w @ convention)


def intrinsic_from_frame(frame, size):
    camera = frame["camera"]
    fx = size / (2.0 * math.tan(float(camera["angle_x"]) / 2.0))
    fy = size / (2.0 * math.tan(float(camera["angle_y"]) / 2.0))
    cx = size * (0.5 - float(camera.get("shift_x", 0.0)))
    cy = size * (0.5 + float(camera.get("shift_y", 0.0)))
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], np.float64)


def archive_member(object_id: str, index: int):
    return f"{ARCHIVE_PREFIX}{object_id}/{object_id}_{index:02d}.png"


def decode_rgba(payload: bytes, size: int):
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3 or image.shape[2] != 4:
        raise RuntimeError("ABO render is not a decodable RGBA image")
    if image.dtype == np.uint16:
        image = ((image.astype(np.uint32) + 128) // 257).astype(np.uint8)
    elif image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if image.shape[:2] != (size, size):
        image = cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)
    alpha = image[..., 3]
    foreground = alpha > 127
    bgr = image[..., :3].copy()
    bgr[~foreground] = 0
    return bgr, foreground.astype(np.uint8) * 255


def worker_init(archive_path: str, settings: dict):
    global _ARCHIVE, _ARGS
    _ARCHIVE = zipfile.ZipFile(archive_path)
    _ARGS = settings


def build_one(task):
    object_id, split, category = task
    root = Path(_ARGS["output"]) / ("blind" if split == "test" else "trainval")
    image_root = root / "images" / object_id
    completion_root = root / "completion" / object_id
    mask_root = completion_root / "masks"
    cameras_path = completion_root / "cameras.json"
    expected_images = [image_root / f"{index:02d}.jpg" for index in range(_ARGS["views"])]
    expected_masks = [mask_root / f"{index:02d}.png" for index in range(_ARGS["views"])]
    if cameras_path.exists() and all(path.exists() for path in expected_images + expected_masks):
        meta = json.loads((completion_root / "meta.json").read_text())
        return object_id, split, meta

    transform_name = f"{ARCHIVE_PREFIX}{object_id}/transforms.json"
    transforms = json.loads(_ARCHIVE.read(transform_name))
    frames_by_index = {frame_index(frame): frame for frame in transforms["frames"]}
    if sorted(frames_by_index) != list(range(30)):
        raise RuntimeError(f"{object_id}: transforms do not enumerate 30 views")
    frames = [frames_by_index[index] for index in range(30)]
    directions = camera_directions(frames)
    selected_positions = coverage_preserving_views(directions, _ARGS["views"])
    coverage = horizontal_coverage(directions[selected_positions])
    if coverage < _ARGS["min_coverage_deg"]:
        raise RuntimeError(f"{object_id}: horizontal coverage {coverage:.2f} deg")

    image_root.mkdir(parents=True, exist_ok=True)
    mask_root.mkdir(parents=True, exist_ok=True)
    cameras = {}
    selected_source_indices = []
    foreground_fractions = []
    for output_index, position in enumerate(selected_positions):
        frame = frames[position]
        source_index = frame_index(frame)
        bgr, mask = decode_rgba(_ARCHIVE.read(archive_member(object_id, source_index)), _ARGS["size"])
        cv2.imwrite(str(image_root / f"{output_index:02d}.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        cv2.imwrite(str(mask_root / f"{output_index:02d}.png"), mask, [cv2.IMWRITE_PNG_COMPRESSION, 6])
        cameras[f"{output_index:02d}"] = {
            "extrinsic": opengl_c2w_to_opencv_w2c(frame["transform_matrix"])[:3].tolist(),
            "intrinsic": intrinsic_from_frame(frame, _ARGS["size"]).tolist(),
            "height": _ARGS["size"],
            "width": _ARGS["size"],
            "source_index": source_index,
        }
        selected_source_indices.append(source_index)
        foreground_fractions.append(float((mask > 127).mean()))
    cameras_path.write_text(json.dumps(cameras, indent=2) + "\n")
    meta = {
        "source": "Amazon Berkeley Objects 3D reconstruction renders",
        "object_id": object_id,
        "category": category,
        "split": split,
        "views": _ARGS["views"],
        "selected_source_indices": selected_source_indices,
        "horizontal_coverage_deg": coverage,
        "foreground_fraction_mean": float(np.mean(foreground_fractions)),
        "image_size": _ARGS["size"],
        "background": "black_from_original_alpha",
        "license": "CC BY 4.0",
    }
    (completion_root / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return object_id, split, meta


def record(object_id: str, meta: dict):
    count = int(meta["views"])
    return {
        "scene": object_id,
        "category": meta.get("category", "abo_product"),
        "renamed_view_indices": list(range(count)),
        "completion_original_indices": list(range(count)),
        "mapping_costs": [0.0] * count,
        "mapping_method": "native_abo_blender_cameras",
        "mapping_cost_mean": 0.0,
        "mapping_cost_max": 0.0,
        "orbit_coverage_deg": float(meta["horizontal_coverage_deg"]),
    }


def main():
    args = parse_args()
    with zipfile.ZipFile(args.archive) as archive:
        objects, inventory = discover_objects(archive)
        valid_objects, coverage_by_object, rejected_coverage = [], {}, {}
        for object_id in objects:
            transform_name = f"{ARCHIVE_PREFIX}{object_id}/transforms.json"
            try:
                transforms = json.loads(archive.read(transform_name))
                frames_by_index = {frame_index(frame): frame for frame in transforms["frames"]}
                if sorted(frames_by_index) != list(range(30)):
                    raise ValueError("transforms do not enumerate 30 views")
                frames = [frames_by_index[index] for index in range(30)]
                directions = camera_directions(frames)
                selected = coverage_preserving_views(directions, args.views)
                coverage = horizontal_coverage(directions[selected])
                if coverage < args.min_coverage_deg:
                    rejected_coverage[object_id] = coverage
                else:
                    valid_objects.append(object_id)
                    coverage_by_object[object_id] = coverage
            except Exception as error:
                rejected_coverage[object_id] = str(error)
    minimum_required = args.train_scenes + args.test_scenes
    if len(valid_objects) < minimum_required:
        raise RuntimeError(
            f"only {len(valid_objects)} coverage-valid objects; {minimum_required} required"
        )
    validation_scenes = min(
        args.validation_scenes,
        len(valid_objects) - args.train_scenes - args.test_scenes,
    )
    required = args.train_scenes + validation_scenes + args.test_scenes
    ranked = sorted(valid_objects, key=lambda value: stable_rank(value, args.seed))[:required]
    categories = load_product_types(args.listings_root, ranked)
    test_ids = set(ranked[:args.test_scenes])
    validation_ids = set(ranked[args.test_scenes:args.test_scenes + validation_scenes])
    train_ids = set(ranked[args.test_scenes + validation_scenes:])
    split_map = {
        object_id: "test" if object_id in test_ids else
        "validation" if object_id in validation_ids else "train"
        for object_id in ranked
    }
    audit = {
        "archive": str(args.archive.resolve()),
        "inventory": inventory,
        "requested": {
            "train": args.train_scenes,
            "validation": args.validation_scenes,
            "test": args.test_scenes,
        },
        "selected": {
            "train": len(train_ids),
            "validation": len(validation_ids),
            "test": len(test_ids),
        },
        "coverage_valid_objects": len(valid_objects),
        "coverage_rejected_objects": rejected_coverage,
        "coverage_deg": {
            "minimum": min(coverage_by_object.values()),
            "maximum": max(coverage_by_object.values()),
            "mean": float(np.mean(list(coverage_by_object.values()))),
        },
        "selected_category_counts": dict(sorted(Counter(categories.values()).items())),
        "seed": args.seed,
        "instance_disjoint": True,
        "blind_ids_sha256": hashlib.sha256("\n".join(sorted(test_ids)).encode()).hexdigest(),
    }
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "source_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
    if args.audit_only:
        print(json.dumps(audit, indent=2))
        return

    settings = {
        "output": str(args.output), "views": args.views, "size": args.size,
        "min_coverage_deg": args.min_coverage_deg,
    }
    results = {}
    tasks = [(object_id, split_map[object_id], categories[object_id]) for object_id in ranked]
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=worker_init,
        initargs=(str(args.archive), settings),
    ) as executor:
        for index, (object_id, split, meta) in enumerate(executor.map(build_one, tasks), 1):
            results[object_id] = (split, meta)
            if index % 25 == 0 or index == len(tasks):
                (args.output / "build_progress.json").write_text(json.dumps({
                    "completed": index, "total": len(tasks), "last_object": object_id,
                }, indent=2) + "\n")
                print(f"BUILD_ABO {index}/{len(tasks)} {object_id}", flush=True)

    train_records, validation_records, test_records = [], [], []
    for object_id in ranked:
        split, meta = results[object_id]
        target = test_records if split == "test" else validation_records if split == "validation" else train_records
        target.append(record(object_id, meta))
    trainval = args.output / "trainval"
    blind = args.output / "blind"
    protocol_trainval = {
        "protocol": "abo_vggt_fullorbit_v1",
        "seed": args.seed,
        "train_root": str((trainval / "images").resolve()),
        "completion_root": str((trainval / "completion").resolve()),
        "test_root_declared_but_never_opened": str(blind.resolve()),
        "train_scenes": train_records,
        "validation_scenes": validation_records,
        "counts": {"train": len(train_records), "validation": len(validation_records), "test": len(test_records)},
        "filters": {"views": args.views, "min_coverage_deg": args.min_coverage_deg, "image_size": args.size},
        "leakage_guards": {"test_split_read": False, "instance_disjoint": True, "physical_roots_separate": True},
        "license": "CC BY 4.0",
    }
    protocol_blind = {
        "protocol": "abo_vggt_blind_v1",
        "seed": args.seed,
        "test_root": str((blind / "images").resolve()),
        "completion_root": str((blind / "completion").resolve()),
        "test_scenes": test_records,
        "selection_frozen": True,
        "blind_ids_sha256": audit["blind_ids_sha256"],
    }
    (args.output / "protocol_trainval.json").write_text(json.dumps(protocol_trainval, indent=2) + "\n")
    (args.output / "protocol_blind_test.json").write_text(json.dumps(protocol_blind, indent=2) + "\n")
    print(json.dumps(protocol_trainval["counts"], indent=2), flush=True)


if __name__ == "__main__":
    main()
