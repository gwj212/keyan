#!/usr/bin/env python3
"""Inspect a raw dataset with one of the nine scene adapters."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt.data.adapters import get_adapter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--min-views", type=int, default=5)
    parser.add_argument("--decode-images", type=int, default=20)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    adapter = get_adapter(args.dataset)
    scenes = []
    total_images = total_bytes = decoded = 0
    errors: list[dict[str, str]] = []

    for scene in adapter.discover(
        root, min_views=args.min_views, max_scenes=args.max_scenes
    ):
        scene_bytes = sum(path.stat().st_size for path in scene.images)
        scenes.append({
            "scene_id": scene.scene_id,
            "split": scene.split,
            "views": len(scene.images),
            "bytes": scene_bytes,
            "image_dir": str(scene.image_dir),
        })
        total_images += len(scene.images)
        total_bytes += scene_bytes
        for path in scene.images:
            if decoded >= args.decode_images:
                break
            try:
                with Image.open(path) as image:
                    image.verify()
                decoded += 1
            except Exception as exc:  # report the source path; never modify it
                errors.append({"path": str(path), "error": str(exc)})

    view_counts = [int(scene["views"]) for scene in scenes]
    report = {
        "status": "pass" if scenes and not errors else "failed",
        "dataset": adapter.name,
        "adapter": adapter.description,
        "root": str(root),
        "scenes": len(scenes),
        "images": total_images,
        "bytes": total_bytes,
        "min_views": min(view_counts) if view_counts else 0,
        "max_views": max(view_counts) if view_counts else 0,
        "decoded_images": decoded,
        "errors": errors,
        "scene_preview": scenes[:20],
    }
    payload = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(payload, end="")
    if report["status"] != "pass":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
