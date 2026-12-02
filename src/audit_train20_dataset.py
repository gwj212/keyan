#!/usr/bin/env python3
"""Audit whether the 20-view training split is suitable for 360 completion.

This is a read-only audit.  It measures camera-orbit coverage, foreground
cropping, blur/exposure and adjacent-frame redundancy without opening the
external test split.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
VENDOR = PROJECT / "vendor"
sys.path[:0] = [str(PROJECT / "src"), str(VENDOR), "/root/vggt", "/root/genvggt360/vendor"]

from co3d_geometry_helpers import load_scene_views


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--protocol", type=Path,
        default=Path("/root/genvggt360/legacy/co3d_protocol.json"),
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--image-scenes", type=int, default=1000)
    parser.add_argument("--split", choices=("train", "validation"), default="train")
    return parser.parse_args()


def camera_centres(extrinsics):
    rotation = extrinsics[:, :3, :3]
    translation = extrinsics[:, :3, 3]
    return -np.einsum("nij,nj->ni", rotation.transpose(0, 2, 1), translation)


def look_at_centre(extrinsics):
    centres = camera_centres(extrinsics)
    forward = extrinsics[:, :3, :3].transpose(0, 2, 1)[:, :, 2]
    forward /= np.linalg.norm(forward, axis=1, keepdims=True).clip(1e-8)
    identity = np.eye(3)
    projectors = identity[None] - forward[:, :, None] * forward[:, None, :]
    system = projectors.sum(0) + 1e-5 * identity
    right = np.einsum("nij,nj->i", projectors, centres)
    return np.linalg.solve(system, right)


def circular_coverage_degrees(directions):
    # Directions already originate at the estimated look-at centre.  Do not
    # recenter them around their own mean: doing so makes a short camera arc
    # falsely look like a complete circle around the arc centroid.
    _, _, vh = np.linalg.svd(directions, full_matrices=False)
    plane = vh[:2]
    coordinates = directions @ plane.T
    angles = np.sort(np.mod(np.arctan2(coordinates[:, 1], coordinates[:, 0]), 2 * np.pi))
    gaps = np.diff(np.r_[angles, angles[0] + 2 * np.pi])
    largest_gap = float(gaps.max())
    coverage = 2 * np.pi - largest_gap
    return math.degrees(coverage), math.degrees(largest_gap)


def camera_metrics(views):
    extrinsics = np.stack([
        np.vstack((np.asarray(view["extrinsic"], dtype=np.float64), [0, 0, 0, 1]))
        for view in views
    ])
    centres = camera_centres(extrinsics)
    centre = look_at_centre(extrinsics)
    rays = centres - centre[None]
    radii = np.linalg.norm(rays, axis=1)
    directions = rays / radii[:, None].clip(1e-8)
    cosine = np.clip(directions @ directions.T, -1, 1)
    max_pair_angle = math.degrees(float(np.arccos(cosine).max()))
    orbit_coverage, largest_gap = circular_coverage_degrees(directions)
    adjacent = np.degrees(np.arccos(np.clip((directions[:-1] * directions[1:]).sum(1), -1, 1)))
    elevation = np.degrees(np.arcsin(np.clip(directions[:, 2], -1, 1)))
    return {
        "orbit_coverage_deg": orbit_coverage,
        "largest_orbit_gap_deg": largest_gap,
        "max_pair_angle_deg": max_pair_angle,
        "adjacent_angle_mean_deg": float(adjacent.mean()),
        "adjacent_angle_max_deg": float(adjacent.max()),
        "radius_cv": float(radii.std() / max(radii.mean(), 1e-8)),
        "elevation_span_deg": float(elevation.max() - elevation.min()),
    }


def read_gray(path, size=96):
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(path)
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA)


def image_metrics(views):
    images, masks = [], []
    sharpness, brightness, clipping, foreground_fraction = [], [], [], []
    for view in views:
        gray = read_gray(view["image"])
        mask = read_gray(view["mask"])
        images.append(gray.astype(np.float32) / 255.0)
        masks.append(mask > 127)
        sharpness.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
        brightness.append(float(gray.mean() / 255.0))
        foreground_fraction.append(float((mask > 127).mean()))
        edge = np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]]
        clipping.append(float((edge > 127).mean()))
    adjacent_l1 = [float(np.abs(images[i] - images[i - 1]).mean()) for i in range(1, len(images))]
    adjacent_mask_iou = []
    for index in range(1, len(masks)):
        union = np.logical_or(masks[index], masks[index - 1]).sum()
        intersection = np.logical_and(masks[index], masks[index - 1]).sum()
        adjacent_mask_iou.append(float(intersection / max(union, 1)))
    return {
        "sharpness_median": float(np.median(sharpness)),
        "sharpness_min": float(np.min(sharpness)),
        "brightness_mean": float(np.mean(brightness)),
        "brightness_span": float(np.max(brightness) - np.min(brightness)),
        "foreground_fraction_mean": float(np.mean(foreground_fraction)),
        "mask_border_contact_mean": float(np.mean(clipping)),
        "adjacent_rgb_l1_mean": float(np.mean(adjacent_l1)),
        "adjacent_mask_iou_mean": float(np.mean(adjacent_mask_iou)),
    }


def summarize(rows, key):
    values = np.asarray([row[key] for row in rows if key in row and np.isfinite(row[key])])
    return {
        "mean": float(values.mean()), "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)), "p90": float(np.percentile(values, 90)),
        "min": float(values.min()), "max": float(values.max()), "count": int(len(values)),
    }


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads(args.protocol.read_text())
    records = protocol[f"{args.split}_scenes"]
    if args.max_scenes:
        records = records[: args.max_scenes]
    image_limit = min(int(args.image_scenes), len(records))
    rows = []
    category_counts = defaultdict(int)
    for index, record in enumerate(records):
        views = load_scene_views(record, protocol)
        row = {"scene": record["scene"], "category": record["category"], "views": len(views)}
        row.update(camera_metrics(views))
        meta = json.loads((Path(protocol["completion_root"]) / record["scene"] / "meta.json").read_text())
        row["source_quality"] = float(meta.get("quality", math.nan))
        row["source_frames"] = int(meta.get("n_frames", 0))
        if index < image_limit:
            row.update(image_metrics(views))
        rows.append(row)
        category_counts[row["category"]] += 1
        if (index + 1) % 250 == 0:
            print(f"AUDIT {index + 1}/{len(records)}", flush=True)
    keys = sorted({key for row in rows for key, value in row.items() if isinstance(value, (int, float)) and key != "views"})
    summary = {key: summarize(rows, key) for key in keys}
    coverage = np.asarray([row["orbit_coverage_deg"] for row in rows])
    report = {
        "split": f"{args.split} only", "test_split_accessed": False,
        "scenes": len(rows), "image_audited_scenes": image_limit,
        "category_counts": dict(sorted(category_counts.items())),
        "summary": summary,
        "coverage_rates": {
            "below_90_deg": float((coverage < 90).mean()),
            "below_180_deg": float((coverage < 180).mean()),
            "at_least_270_deg": float((coverage >= 270).mean()),
            "at_least_320_deg": float((coverage >= 320).mean()),
        },
        "rows": rows,
    }
    (args.output / "dataset_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print("SUMMARY " + json.dumps({
        "scenes": len(rows), "coverage_rates": report["coverage_rates"],
        "orbit_coverage_deg": summary["orbit_coverage_deg"],
        "source_quality": summary["source_quality"],
        "sharpness_median": summary.get("sharpness_median"),
        "adjacent_rgb_l1_mean": summary.get("adjacent_rgb_l1_mean"),
    }), flush=True)


if __name__ == "__main__":
    main()
