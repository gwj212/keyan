#!/usr/bin/env python3
"""Freeze a leakage-safe uCO3D object-plus-background dataset protocol.

This script reads metadata only. It never opens RGB, masks, splats, point
clouds, or blind-test frames, and it does not select sequences using model
results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sqlite3
import statistics
import struct
from collections import defaultdict
from pathlib import Path


DEFAULT_SUPER_CATEGORIES = (
    "baby_and_toddler_items",
    "books_and_reading_materials",
    "clothing",
    "communication_devices",
    "gardening_tools",
    "home_décor",
    "musical_instruments",
    "photography_equipment",
    "public_vehicles",
    "sporting_goods",
)

DEFAULT_MODALITIES = (
    "rgb_videos",
    "mask_videos",
    "gaussian_splats",
    "sparse_point_clouds",
    "segmented_point_clouds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--set-list", type=Path, required=True)
    parser.add_argument("--archive-index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train", type=int, default=7700)
    parser.add_argument("--validation", type=int, default=300)
    parser.add_argument("--blind", type=int, default=300)
    parser.add_argument("--min-frames", type=int, default=180)
    parser.add_argument("--views", type=int, default=20)
    parser.add_argument("--min-coverage-deg", type=float, default=300.0)
    parser.add_argument("--min-foreground-ratio", type=float, default=0.03)
    parser.add_argument("--max-foreground-ratio", type=float, default=0.85)
    parser.add_argument("--seed", default="genvggt360-uco3d-v1")
    parser.add_argument(
        "--super-categories",
        default=",".join(DEFAULT_SUPER_CATEGORIES),
        help="Comma-separated official uCO3D super categories.",
    )
    return parser.parse_args()


def stable_key(seed: str, *parts: object) -> str:
    value = "\0".join((seed, *(str(part) for part in parts)))
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def finite_or_none(value: object) -> float | None:
    if value is None:
        return None
    result = float(value)
    return result if math.isfinite(result) else None


def circular_coverage_deg(angles: list[float]) -> float:
    wrapped = sorted(angle % (2.0 * math.pi) for angle in angles)
    if len(wrapped) < 2:
        return 0.0
    gaps = [right - left for left, right in zip(wrapped, wrapped[1:])]
    gaps.append(wrapped[0] + 2.0 * math.pi - wrapped[-1])
    return math.degrees(2.0 * math.pi - max(gaps))


def select_view_numbers(frames: list[tuple[int, float]], count: int) -> list[int]:
    if len(frames) <= count:
        return [frame for frame, _ in frames]
    targets = [2.0 * math.pi * index / count for index in range(count)]
    available = set(range(len(frames)))
    selected = []
    for target in targets:
        index = min(
            available,
            key=lambda item: abs(
                math.atan2(
                    math.sin(frames[item][1] - target),
                    math.cos(frames[item][1] - target),
                )
            ),
        )
        selected.append(frames[index][0])
        available.remove(index)
    return selected


def load_candidates(args: argparse.Namespace, super_categories: list[str]) -> list[dict]:
    connection = sqlite3.connect(f"file:{args.set_list}?mode=ro", uri=True)
    connection.execute("ATTACH DATABASE ? AS metadata", (str(args.metadata),))
    placeholders = ",".join("?" for _ in super_categories)
    query = f"""
        SELECT
            lengths.sequence_name,
            lengths.category,
            lengths.super_category,
            lengths.num_frames,
            lengths.subset,
            annots._video_path,
            annots._mask_video_path,
            annots._sparse_point_cloud_path,
            annots._segmented_point_cloud_path,
            annots._gaussian_splats_dir,
            annots._sparse_point_cloud_n_points,
            annots._segmented_point_cloud_n_points,
            annots._gaussian_splats_n_gaussians,
            annots._reconstruction_quality_viewpoint,
            annots._reconstruction_quality_sfm_n_registered_cameras,
            annots._reconstruction_quality_gaussian_splats_psnr,
            annots._reconstruction_quality_gaussian_splats_ssim,
            annots._reconstruction_quality_gaussian_splats_lpips
        FROM sequence_lengths AS lengths
        JOIN metadata.sequence_annots AS annots
          ON annots.sequence_name = lengths.sequence_name
        WHERE lengths.super_category IN ({placeholders})
          AND lengths.num_frames >= ?
          AND annots._video_path IS NOT NULL
          AND annots._mask_video_path IS NOT NULL
          AND annots._sparse_point_cloud_path IS NOT NULL
          AND annots._segmented_point_cloud_path IS NOT NULL
          AND annots._gaussian_splats_dir IS NOT NULL
          AND annots._sparse_point_cloud_n_points > 0
          AND annots._segmented_point_cloud_n_points > 0
          AND annots._gaussian_splats_n_gaussians > 0
    """
    rows = connection.execute(query, (*super_categories, args.min_frames)).fetchall()
    connection.close()
    candidates = []
    for row in rows:
        candidates.append(
            {
                "sequence_name": row[0],
                "category": row[1],
                "super_category": row[2],
                "num_frames": int(row[3]),
                "upstream_subset": row[4],
                "paths": {
                    "rgb_video": row[5],
                    "mask_video": row[6],
                    "sparse_point_cloud": row[7],
                    "segmented_point_cloud": row[8],
                    "gaussian_splats": row[9],
                },
                "counts": {
                    "sparse_points": int(row[10]),
                    "segmented_points": int(row[11]),
                    "gaussians": int(row[12]),
                },
                "quality": {
                    "viewpoint": finite_or_none(row[13]),
                    "registered_cameras": finite_or_none(row[14]),
                    "gaussian_psnr": finite_or_none(row[15]),
                    "gaussian_ssim": finite_or_none(row[16]),
                    "gaussian_lpips": finite_or_none(row[17]),
                },
            }
        )
    return candidates


def filter_by_camera_geometry(args: argparse.Namespace, candidates: list[dict]) -> list[dict]:
    connection = sqlite3.connect(f"file:{args.metadata}?mode=ro", uri=True)
    accepted = []
    for index, record in enumerate(candidates, start=1):
        rows = connection.execute(
            """
            SELECT frame_number, _viewpoint_R, _viewpoint_T, _image_size, _mask_mass
            FROM frame_annots
            WHERE sequence_name = ? AND _viewpoint_R IS NOT NULL
              AND _viewpoint_T IS NOT NULL AND _image_size IS NOT NULL
            ORDER BY frame_number
            """,
            (record["sequence_name"],),
        ).fetchall()
        angles_and_frames: list[tuple[int, float]] = []
        foreground_ratios = []
        for frame_number, rotation_blob, translation_blob, size_blob, mask_mass in rows:
            rotation = struct.unpack("<9f", rotation_blob)
            translation = struct.unpack("<3f", translation_blob)
            camera_x = -sum(rotation[column] * translation[column] for column in range(3))
            camera_z = -sum(rotation[6 + column] * translation[column] for column in range(3))
            angle = math.atan2(camera_x, camera_z) % (2.0 * math.pi)
            angles_and_frames.append((int(frame_number), angle))
            height, width = struct.unpack("<2i", size_blob)
            pixels = height * width
            if mask_mass is not None and pixels > 0:
                foreground_ratios.append(float(mask_mass) / pixels)
        coverage = circular_coverage_deg([angle for _, angle in angles_and_frames])
        foreground = statistics.median(foreground_ratios) if foreground_ratios else None
        passed = (
            len(rows) >= args.min_frames
            and len(rows) >= args.views
            and coverage >= args.min_coverage_deg
            and foreground is not None
            and args.min_foreground_ratio <= foreground <= args.max_foreground_ratio
        )
        record["geometry_audit"] = {
            "valid_camera_frames": len(rows),
            "horizontal_coverage_deg": coverage,
            "foreground_ratio_median": foreground,
            "background_ratio_median": None if foreground is None else 1.0 - foreground,
            "selected_frame_numbers": select_view_numbers(angles_and_frames, args.views),
            "passed": passed,
        }
        if passed:
            accepted.append(record)
        if index % 500 == 0:
            print(f"Audited {index}/{len(candidates)} sequences; accepted {len(accepted)}", flush=True)
    connection.close()
    return accepted


def balanced_take(records: list[dict], count: int, seed: str) -> list[dict]:
    by_category: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
    for category, values in by_category.items():
        values.sort(key=lambda item: stable_key(seed, category, item["sequence_name"]))
    categories = sorted(by_category, key=lambda category: stable_key(seed, "category", category))
    chosen = []
    round_index = 0
    while len(chosen) < count:
        added = False
        for category in categories:
            values = by_category[category]
            if round_index < len(values):
                chosen.append(values[round_index])
                added = True
                if len(chosen) == count:
                    break
        if not added:
            raise RuntimeError(f"Only {len(chosen)} eligible records are available; need {count}")
        round_index += 1
    return chosen


def allocate_split(
    records: list[dict], count: int, seed: str, min_remaining_per_category: int = 1
) -> tuple[list[dict], list[dict]]:
    """Allocate a balanced holdout while retaining every selected category in train."""
    by_category: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_category[record["category"]].append(record)
    for category, values in by_category.items():
        values.sort(key=lambda item: stable_key(seed, category, item["sequence_name"]))
    categories = sorted(by_category, key=lambda category: stable_key(seed, "category", category))
    chosen = []
    while len(chosen) < count:
        added = False
        for category in categories:
            values = by_category[category]
            if len(values) > min_remaining_per_category:
                chosen.append(values.pop())
                added = True
                if len(chosen) == count:
                    break
        if not added:
            raise RuntimeError(
                f"Cannot allocate {count} holdouts while retaining "
                f"{min_remaining_per_category} record(s) per category"
            )
    remainder = [record for values in by_category.values() for record in values]
    return chosen, remainder


def category_counts(records: list[dict]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for record in records:
        counts[record["category"]] += 1
    return dict(sorted(counts.items()))


def shard_plan(index_path: Path, super_categories: list[str]) -> dict:
    index = json.loads(index_path.read_text())
    files = []
    for modality in DEFAULT_MODALITIES:
        for super_category in super_categories:
            shards = index[modality][super_category]
            for shard in shards.values():
                files.append(
                    {
                        "modality": modality,
                        "super_category": super_category,
                        "filename": shard["filename"],
                        "sha256sum": shard["sha256sum"],
                        "file_size_bytes": int(shard["file_size_bytes"]),
                    }
                )
    return {
        "modalities": list(DEFAULT_MODALITIES),
        "super_categories": super_categories,
        "archive_count": len(files),
        "total_archive_bytes": sum(item["file_size_bytes"] for item in files),
        "archives": sorted(files, key=lambda item: (item["modality"], item["filename"])),
    }


def main() -> None:
    args = parse_args()
    super_categories = sorted(
        {item.strip() for item in args.super_categories.split(",") if item.strip()}
    )
    required = args.train + args.validation + args.blind
    metadata_candidates = load_candidates(args, super_categories)
    candidates = filter_by_camera_geometry(args, metadata_candidates)
    selected = balanced_take(candidates, required, args.seed + ":selected")
    blind, remainder = allocate_split(selected, args.blind, args.seed + ":blind")
    validation, train = allocate_split(
        remainder, args.validation, args.seed + ":validation"
    )
    if len(train) != args.train:
        raise AssertionError((len(train), args.train))

    split_records = {
        "train": sorted(train, key=lambda item: item["sequence_name"]),
        "validation": sorted(validation, key=lambda item: item["sequence_name"]),
        "blind_test": sorted(blind, key=lambda item: item["sequence_name"]),
    }
    id_sets = {
        split: {item["sequence_name"] for item in records}
        for split, records in split_records.items()
    }
    if any(
        id_sets[left] & id_sets[right]
        for left, right in (("train", "validation"), ("train", "blind_test"), ("validation", "blind_test"))
    ):
        raise AssertionError("Sequence leakage across splits")

    args.output.mkdir(parents=True, exist_ok=True)
    blind_hash = hashlib.sha256(
        "\n".join(sorted(id_sets["blind_test"])).encode("utf-8")
    ).hexdigest()
    for split, records in split_records.items():
        write_json(
            args.output / f"protocol_{split}.json",
            {
                "protocol": "uco3d_vggt360_v1",
                "split": split,
                "sealed": split == "blind_test",
                "records": records,
            },
        )
    write_json(args.output / "download_plan.json", shard_plan(args.archive_index, super_categories))
    write_json(
        args.output / "source_audit.json",
        {
            "protocol": "uco3d_vggt360_v1",
            "seed": args.seed,
            "metadata_only_selection": True,
            "blind_images_opened": False,
            "source_subset": "static-categories-accurate-reconstruction",
            "super_categories": super_categories,
            "min_frames": args.min_frames,
            "views": args.views,
            "min_coverage_deg": args.min_coverage_deg,
            "foreground_ratio_range": [
                args.min_foreground_ratio,
                args.max_foreground_ratio,
            ],
            "metadata_candidates": len(metadata_candidates),
            "eligible_records": len(candidates),
            "selected_records": required,
            "counts": {split: len(records) for split, records in split_records.items()},
            "category_counts": {
                split: category_counts(records) for split, records in split_records.items()
            },
            "blind_ids_sha256": blind_hash,
            "leakage_guards": {
                "sequence_ids_disjoint": True,
                "blind_images_opened": False,
                "selection_used_model_results": False,
            },
        },
    )


if __name__ == "__main__":
    main()
