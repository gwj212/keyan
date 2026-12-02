#!/usr/bin/env python3
"""Render a saved full-view teacher checkpoint against its real GT views."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch.nn.functional as F

from audit_fullview_teacher import evaluate
from train_anisotropic_real_k import dataset_cameras
from co3d_geometry_helpers import (
    load_scene_views,
    object_masks,
    valid_canvas_mask,
)
from vggt.utils.load_fn import load_and_preprocess_images


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path(
        "/root/genvggt360/legacy/co3d_protocol.json"
    ))
    parser.add_argument("--scene", required=True)
    parser.add_argument("--teacher", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-size", type=int, default=192)
    return parser.parse_args()


def save_pair_montage(path, target_images, renders, size):
    selected = [0, 5, 10, 15]
    by_index = dict(renders)
    label = 34
    canvas = Image.new("RGB", (size * 2, len(selected) * (size + label)), "white")
    draw = ImageDraw.Draw(canvas)
    for row, index in enumerate(selected):
        target = F.interpolate(
            target_images[index:index + 1].float(), (size, size),
            mode="bilinear", align_corners=False, antialias=True,
        )[0]
        rendered = by_index[index]
        y = row * (size + label)
        draw.text((8, y + 8), f"view {index}: GT", fill="black")
        draw.text((size + 8, y + 8), "teacher20 (10k-step fit)", fill="black")
        for column, tensor in enumerate((target, rendered)):
            array = (
                tensor.clamp(0, 1).permute(1, 2, 0).numpy() * 255
            ).round().astype(np.uint8)
            canvas.paste(Image.fromarray(array), (column * size, y + label))
    canvas.save(path)


def main():
    args = parse_args()
    protocol = json.loads(args.protocol.read_text())
    records = protocol["train_scenes"] + protocol["validation_scenes"]
    record = next(record for record in records if record["scene"] == args.scene)
    views = load_scene_views(record, protocol)
    images = load_and_preprocess_images([view["image"] for view in views], mode="pad")
    masks = object_masks(views)
    valid = valid_canvas_mask(views)
    checkpoint = torch.load(args.teacher, map_location="cpu")
    gaussians = {key: value.cuda().float() for key, value in checkpoint["gaussians"].items()}
    extrinsics, intrinsics = dataset_cameras(views)
    metrics, renders = evaluate(
        gaussians, extrinsics.cuda(), intrinsics.cuda(), images, masks, valid,
        list(range(20)), args.render_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_pair_montage(args.output, images, renders, args.render_size)
    args.output.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps(metrics), flush=True)


if __name__ == "__main__":
    main()
