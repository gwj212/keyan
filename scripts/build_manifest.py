#!/usr/bin/env python3
"""Convert a documented raw layout into normalized scene-window JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vggt.data.adapters import get_adapter
from vggt.data.adapters.base import make_windows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--split", default="train", choices=("train", "val", "test", "all"))
    parser.add_argument("--min-views", type=int, default=5)
    parser.add_argument("--max-views", type=int, default=20)
    parser.add_argument("--window-stride", type=int, default=20)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--report", type=Path)
    return parser.parse_args()


def sample_key(dataset: str, scene_id: str, window_index: int) -> str:
    identity = f"{scene_id}#{window_index}"
    readable = "".join(c if c.isalnum() or c in "-_" else "_" for c in scene_id)[-64:]
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()[:12]
    return f"{dataset}__{readable}__w{window_index:05d}__{digest}"


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"Manifest already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    adapter = get_adapter(args.dataset)

    samples = images = source_scenes = skipped_split = 0
    split_counts: dict[str, int] = {}
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        for scene in adapter.discover(
            root,
            min_views=args.min_views,
            max_scenes=args.max_samples,
        ):
            source_scenes += 1
            split_counts[scene.split] = split_counts.get(scene.split, 0) + 1
            if args.split != "all" and scene.split != args.split:
                skipped_split += 1
                continue
            windows = make_windows(
                scene.images,
                min_views=args.min_views,
                max_views=args.max_views,
                stride=args.window_stride,
            )
            for window_index, window in enumerate(windows):
                record = {
                    "format_version": 1,
                    "dataset": adapter.name,
                    "split": scene.split,
                    "scene_id": scene.scene_id,
                    "sample_id": f"{scene.scene_id}/window_{window_index:05d}",
                    "key": sample_key(adapter.name, scene.scene_id, window_index),
                    "images": [path.relative_to(root).as_posix() for path in window],
                    "num_views": len(window),
                    "metadata": scene.metadata,
                }
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                samples += 1
                images += len(window)
                if args.max_samples > 0 and samples >= args.max_samples:
                    break
            if args.max_samples > 0 and samples >= args.max_samples:
                break

    report = {
        "status": "pass" if samples else "failed",
        "dataset": adapter.name,
        "root": str(root),
        "manifest": str(output),
        "source_scenes_seen": source_scenes,
        "samples": samples,
        "images": images,
        "split_counts": split_counts,
        "skipped_other_splits": skipped_split,
        "min_views": args.min_views,
        "max_views": args.max_views,
        "window_stride": args.window_stride,
        "max_samples": args.max_samples,
    }
    report_path = args.report or output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not samples:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
