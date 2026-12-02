"""CO3D camera, mask and view-sampling helpers retained for historical audits."""
from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps

from train_geodiff_vggt_stage1 import MODEL_CANVAS, PATCH_SIZE


def pad_w2c(value) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32)
    if array.shape == (4, 4):
        return array
    result = np.eye(4, dtype=np.float32)
    result[:3, :4] = array
    return result


def camera_directions(views: list[dict]) -> np.ndarray:
    w2c = np.stack([pad_w2c(view["extrinsic"]) for view in views])
    centres = np.linalg.inv(w2c)[:, :3, 3]
    centre = np.median(centres, axis=0, keepdims=True)
    directions = centres - centre
    norm = np.linalg.norm(directions, axis=1, keepdims=True)
    weak = norm[:, 0] < 1e-6
    if weak.any():
        directions[weak] = centres[weak]
        norm = np.linalg.norm(directions, axis=1, keepdims=True)
    return directions / np.clip(norm, 1e-6, None)


def angular_distance(directions: np.ndarray) -> np.ndarray:
    cosine = np.clip(directions @ directions.T, -1.0, 1.0)
    return np.arccos(cosine) / math.pi


def farthest_subset(distance: np.ndarray, count: int, start: int) -> list[int]:
    chosen = [int(start)]
    while len(chosen) < count:
        nearest = distance[:, chosen].min(axis=1)
        nearest[chosen] = -1
        chosen.append(int(nearest.argmax()))
    return chosen


def load_scene_views(record: dict, protocol: dict) -> list[dict]:
    scene = record["scene"]
    renamed_root = Path(protocol["train_root"]) / scene
    completion_root = Path(protocol["completion_root"]) / scene
    cameras = json.loads((completion_root / "cameras.json").read_text())
    views = []
    mapping_costs = record.get("mapping_costs", [0.0] * len(record["renamed_view_indices"]))
    for renamed, original, mapping_cost in zip(
        record["renamed_view_indices"], record["completion_original_indices"], mapping_costs
    ):
        key = f"{int(original):02d}"
        camera = cameras[key]
        views.append(
            {
                "renamed_index": int(renamed),
                "original_index": int(original),
                "mapping_cost": float(mapping_cost),
                "image": str(renamed_root / f"{int(renamed):02d}.jpg"),
                "mask": str(completion_root / "masks" / f"{key}.png"),
                "extrinsic": camera["extrinsic"],
                "intrinsic": camera["intrinsic"],
                "height": int(camera["height"]),
                "width": int(camera["width"]),
            }
        )
    return views


def valid_canvas_mask(views: list[dict]) -> torch.Tensor:
    valid = torch.zeros((len(views), MODEL_CANVAS, MODEL_CANVAS), dtype=torch.bool)
    for index, view in enumerate(views):
        width, height = int(view["width"]), int(view["height"])
        if width >= height:
            resized_width = MODEL_CANVAS
            resized_height = round(height * MODEL_CANVAS / width / PATCH_SIZE) * PATCH_SIZE
        else:
            resized_height = MODEL_CANVAS
            resized_width = round(width * MODEL_CANVAS / height / PATCH_SIZE) * PATCH_SIZE
        x0 = (MODEL_CANVAS - resized_width) // 2
        y0 = (MODEL_CANVAS - resized_height) // 2
        valid[index, y0 : y0 + resized_height, x0 : x0 + resized_width] = True
    return valid


def object_masks(views: list[dict]) -> torch.Tensor:
    masks = []
    for view in views:
        image = Image.open(view["mask"]).convert("L")
        width, height = image.size
        if width >= height:
            resized_width = MODEL_CANVAS
            resized_height = round(height * MODEL_CANVAS / width / PATCH_SIZE) * PATCH_SIZE
        else:
            resized_height = MODEL_CANVAS
            resized_width = round(width * MODEL_CANVAS / height / PATCH_SIZE) * PATCH_SIZE
        image = image.resize((resized_width, resized_height), Image.Resampling.NEAREST)
        canvas = np.zeros((MODEL_CANVAS, MODEL_CANVAS), dtype=np.bool_)
        x0 = (MODEL_CANVAS - resized_width) // 2
        y0 = (MODEL_CANVAS - resized_height) // 2
        canvas[y0 : y0 + resized_height, x0 : x0 + resized_width] = np.asarray(image) > 127
        masks.append(torch.from_numpy(canvas))
    return torch.stack(masks)


def balanced_validation_records(records: list[dict], limit: int) -> list[dict]:
    groups = defaultdict(list)
    for record in records:
        groups[record["category"]].append(record)
    selected = []
    round_index = 0
    categories = sorted(groups)
    while len(selected) < limit:
        added = False
        for category in categories:
            if round_index < len(groups[category]) and len(selected) < limit:
                selected.append(groups[category][round_index])
                added = True
        if not added:
            break
        round_index += 1
    return selected
