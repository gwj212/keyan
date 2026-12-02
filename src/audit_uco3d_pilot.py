#!/usr/bin/env python3
"""Audit uCO3D pilot geometry and object/background suitability from metadata."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=20)
    parser.add_argument("--min-coverage-deg", type=float, default=300.0)
    parser.add_argument("--min-frames", type=int, default=180)
    return parser.parse_args()


def circular_coverage_deg(angles: np.ndarray) -> float:
    wrapped = np.sort(np.mod(angles, 2.0 * math.pi))
    if len(wrapped) < 2:
        return 0.0
    gaps = np.diff(np.concatenate((wrapped, wrapped[:1] + 2.0 * math.pi)))
    return float(math.degrees(2.0 * math.pi - gaps.max()))


def select_views(frame_numbers: np.ndarray, angles: np.ndarray, count: int) -> list[int]:
    if len(frame_numbers) <= count:
        return [int(value) for value in frame_numbers]
    targets = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    wrapped = np.mod(angles, 2.0 * math.pi)
    available = set(range(len(frame_numbers)))
    chosen = []
    for target in targets:
        index = min(
            available,
            key=lambda item: abs(math.atan2(math.sin(wrapped[item] - target), math.cos(wrapped[item] - target))),
        )
        chosen.append(index)
        available.remove(index)
    return [int(frame_numbers[index]) for index in chosen]


def resolve(root: Path, path: str | None) -> Path | None:
    return None if not path else root / path


def main() -> None:
    args = parse_args()
    metadata = args.root / "metadata.sqlite"
    connection = sqlite3.connect(f"file:{metadata}?mode=ro", uri=True)
    sequences = connection.execute(
        """
        SELECT sequence_name, category, super_category, _video_path,
               _mask_video_path, _sparse_point_cloud_path,
               _segmented_point_cloud_path, _gaussian_splats_dir,
               _gaussian_splats_n_gaussians
        FROM sequence_annots ORDER BY sequence_name
        """
    ).fetchall()
    reports = []
    for sequence in sequences:
        name, category, super_category, *modality_values = sequence
        frames = connection.execute(
            """
            SELECT frame_number, _viewpoint_R, _viewpoint_T, _image_size,
                   _mask_mass
            FROM frame_annots
            WHERE sequence_name = ? AND _viewpoint_R IS NOT NULL
              AND _viewpoint_T IS NOT NULL AND _image_size IS NOT NULL
            ORDER BY frame_number
            """,
            (name,),
        ).fetchall()
        frame_numbers, angles, radii, foreground_ratios = [], [], [], []
        for frame_number, rotation_blob, translation_blob, size_blob, mask_mass in frames:
            rotation = np.frombuffer(rotation_blob, dtype=np.float32).reshape(3, 3)
            translation = np.frombuffer(translation_blob, dtype=np.float32)
            camera_center = -(rotation @ translation)
            frame_numbers.append(int(frame_number))
            angles.append(math.atan2(float(camera_center[0]), float(camera_center[2])))
            radii.append(float(np.linalg.norm(camera_center)))
            size = np.frombuffer(size_blob, dtype=np.int32)
            pixels = int(size[0]) * int(size[1])
            if mask_mass is not None and pixels > 0:
                foreground_ratios.append(float(mask_mass) / pixels)
        frame_numbers_array = np.asarray(frame_numbers, dtype=np.int64)
        angles_array = np.asarray(angles, dtype=np.float64)
        coverage = circular_coverage_deg(angles_array)
        foreground = np.asarray(foreground_ratios, dtype=np.float64)
        modality_paths = {
            "rgb_video": resolve(args.root, modality_values[0]),
            "mask_video": resolve(args.root, modality_values[1]),
            "sparse_point_cloud": resolve(args.root, modality_values[2]),
            "segmented_point_cloud": resolve(args.root, modality_values[3]),
            "gaussian_splats": resolve(args.root, modality_values[4]),
        }
        modalities_ok = all(
            path is not None
            and path.exists()
            and (path.is_dir() or path.stat().st_size > 0)
            for path in modality_paths.values()
        )
        foreground_median = float(np.median(foreground)) if len(foreground) else None
        background_median = None if foreground_median is None else 1.0 - foreground_median
        passed = (
            len(frames) >= args.min_frames
            and coverage >= args.min_coverage_deg
            and modalities_ok
            and foreground_median is not None
            and 0.03 <= foreground_median <= 0.85
            and background_median >= 0.15
            and len(frame_numbers_array) >= args.views
        )
        reports.append(
            {
                "sequence_name": name,
                "category": category,
                "super_category": super_category,
                "valid_camera_frames": len(frames),
                "horizontal_coverage_deg": coverage,
                "camera_radius_median": float(np.median(radii)) if radii else None,
                "foreground_ratio_median": foreground_median,
                "background_ratio_median": background_median,
                "gaussians": int(modality_values[5]),
                "modalities_ok": modalities_ok,
                "selected_frame_numbers": select_views(
                    frame_numbers_array, angles_array, args.views
                ),
                "passed": passed,
            }
        )
    connection.close()
    coverages = np.asarray([item["horizontal_coverage_deg"] for item in reports])
    foreground = np.asarray(
        [item["foreground_ratio_median"] for item in reports if item["foreground_ratio_median"] is not None]
    )
    summary = {
        "root": str(args.root),
        "sequence_count": len(reports),
        "passed": sum(item["passed"] for item in reports),
        "failed": sum(not item["passed"] for item in reports),
        "coverage_deg": {
            "min": float(coverages.min()),
            "median": float(np.median(coverages)),
            "p95": float(np.percentile(coverages, 95)),
            "max": float(coverages.max()),
        },
        "foreground_ratio": {
            "min": float(foreground.min()),
            "median": float(np.median(foreground)),
            "max": float(foreground.max()),
        },
        "records": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
