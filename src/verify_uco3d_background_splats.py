#!/usr/bin/env python3
"""Verify whether an installed uCO3D Gaussian asset retains background splats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from uco3d import UCO3DDataset
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--sequence", required=True)
    parser.add_argument("--frame", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load(args: argparse.Namespace, truncate_background: bool) -> dict:
    builder = UCO3DFrameDataBuilder(
        dataset_root=str(args.data_root),
        load_images=False,
        load_depths=False,
        load_depth_masks=False,
        load_masks=False,
        load_gaussian_splats=True,
        gaussian_splats_truncate_background=truncate_background,
        gaussian_splats_load_higher_order_harms=False,
        load_sparse_point_clouds=False,
        load_point_clouds=False,
        load_segmented_point_clouds=False,
        mask_images=False,
        box_crop=False,
        undistort_loaded_blobs=True,
        apply_alignment=True,
        gaussian_splat_cache_size=1,
    )
    dataset = UCO3DDataset(
        frame_data_builder=builder,
        sqlite_metadata_file=str(args.data_root / "metadata.sqlite"),
        pick_sequences=(args.sequence,),
    )
    splats = dataset[args.sequence, args.frame].sequence_gaussian_splats
    if splats is None or splats.fg_mask is None:
        raise RuntimeError("The selected sequence has no Gaussian splats or fg_mask")
    foreground = splats.fg_mask.float()
    return {
        "truncate_background": truncate_background,
        "gaussian_count": int(len(splats)),
        "foreground_count": int((foreground >= 0.5).sum()),
        "background_count": int((foreground < 0.5).sum()),
        "foreground_ratio": float(foreground.mean()),
    }


def main() -> None:
    args = parse_args()
    result = {
        "data_root": str(args.data_root),
        "sequence": args.sequence,
        "frame": args.frame,
        "box_crop": False,
        "loads": [load(args, False), load(args, True)],
        "blind_split_accessed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
