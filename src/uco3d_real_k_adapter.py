#!/usr/bin/env python3
"""Leakage-safe uCO3D real-K adapter for VGGT-G completion experiments."""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from uco3d import UCO3DDataset
from uco3d.dataset_utils.utils import opencv_cameras_projection_from_uco3d
from uco3d.uco3d_frame_data_builder import UCO3DFrameDataBuilder
from vggt_preprocess import (
    VGGTResizeCrop,
    compute_vggt_resize_crop,
    resize_crop_tensor,
    transform_intrinsics,
)


def load_uco3d_protocol(protocol_dir: Path) -> dict:
    """Load train/validation manifests without reading the sealed blind manifest."""

    splits = {}
    for split in ("train", "validation"):
        payload = json.loads((protocol_dir / f"protocol_{split}.json").read_text())
        if payload.get("sealed", False):
            raise RuntimeError(f"Refusing sealed protocol split: {split}")
        records = []
        for item in payload["records"]:
            record = dict(item)
            record["scene"] = item["sequence_name"]
            records.append(record)
        splits[split] = records
    return {
        "source": "uco3d_vggt360_v1",
        "seed": 20261104,
        "train_scenes": splits["train"],
        "validation_scenes": splits["validation"],
        "leakage_guards": {
            "test_split_read": False,
            "blind_images_opened": False,
        },
    }


def _image_hw(image_size: int | tuple[int, int]) -> tuple[int, int]:
    if isinstance(image_size, int):
        return int(image_size), int(image_size)
    if len(image_size) != 2:
        raise ValueError(f"image_size must be int or (height,width), got {image_size}")
    return int(image_size[0]), int(image_size[1])


def _view_from_frame(
    frame,
    frame_number: int,
    image_size: int | tuple[int, int],
    resize_crop: VGGTResizeCrop | None = None,
) -> dict:
    if resize_crop is None:
        height, width = _image_hw(image_size)
        source_height, source_width = height, width
    else:
        height, width = resize_crop.output_hw
        source_height, source_width = resize_crop.source_hw
    size = torch.tensor([[source_height, source_width]], dtype=torch.int64)
    rotation, translation, intrinsic = opencv_cameras_projection_from_uco3d(
        frame.camera, image_size=size
    )
    if resize_crop is not None:
        intrinsic = transform_intrinsics(intrinsic, resize_crop)
    extrinsic = torch.cat((rotation[0], translation[0, :, None]), dim=1)
    result = {
        "frame_number": int(frame_number),
        "renamed_index": int(frame_number),
        "mapping_cost": 0.0,
        "extrinsic": extrinsic.cpu().numpy().astype(np.float32),
        "intrinsic": intrinsic[0].cpu().numpy().astype(np.float32),
        "width": width,
        "height": height,
        "preprocessed_canvas": True,
    }
    if resize_crop is not None:
        result["preprocess"] = {
            "mode": "vggt_long_side_crop",
            "source_hw": list(resize_crop.source_hw),
            "resized_hw": list(resize_crop.resized_hw),
            "output_hw": list(resize_crop.output_hw),
            "crop_top": int(resize_crop.crop_top),
            "crop_left": int(resize_crop.crop_left),
            "scale_y": float(resize_crop.scale_y),
            "scale_x": float(resize_crop.scale_x),
        }
    return result


def _ring_distance(left: int, right: int, count: int) -> int:
    direct = abs(left - right)
    return min(direct, count - direct)


def _choose_indices(
    total: int,
    condition_count: int,
    target_count: int,
    step: int,
    scene: str,
    policy: str,
) -> tuple[list[int], list[int]]:
    seed = int(hashlib.sha256(f"{scene}:{step}".encode()).hexdigest()[:8], 16)
    rng = random.Random(seed)
    start = rng.randrange(total)
    if policy == "clustered":
        conditions = [(start + index) % total for index in range(condition_count)]
    else:
        conditions = [
            (start + round(index * total / condition_count)) % total
            for index in range(condition_count)
        ]
    conditions = list(dict.fromkeys(conditions))
    cursor = 0
    while len(conditions) < condition_count:
        candidate = (start + cursor) % total
        if candidate not in conditions:
            conditions.append(candidate)
        cursor += 1

    candidates = [index for index in range(total) if index not in conditions]
    targets = []
    while candidates and len(targets) < target_count:
        anchors = conditions + targets
        best_distance = max(
            min(_ring_distance(candidate, anchor, total) for anchor in anchors)
            for candidate in candidates
        )
        tied = [
            candidate
            for candidate in candidates
            if min(_ring_distance(candidate, anchor, total) for anchor in anchors)
            == best_distance
        ]
        selected = tied[rng.randrange(len(tied))]
        targets.append(selected)
        candidates.remove(selected)
    if len(targets) < target_count:
        raise RuntimeError("Insufficient held-out uCO3D target views")
    return conditions, targets


class UCO3DRealKAdapter:
    def __init__(
        self,
        data_root: Path,
        records: list[dict],
        image_size: int | tuple[int, int] = 518,
        load_teacher_gaussians: bool = False,
        preprocess_mode: str | None = None,
        long_side: int = 518,
        patch_size: int = 14,
        minimum_short_side: int = 168,
    ):
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.image_height, self.image_width = _image_hw(image_size)
        if preprocess_mode is None:
            preprocess_mode = "fixed_rect" if not isinstance(image_size, int) else "legacy_square"
        if preprocess_mode not in {"legacy_square", "fixed_rect", "vggt_long_side_crop"}:
            raise ValueError(f"unknown preprocess_mode: {preprocess_mode}")
        self.preprocess_mode = preprocess_mode
        self.long_side = int(long_side)
        self.patch_size = int(patch_size)
        self.minimum_short_side = int(minimum_short_side)
        self.native_rectangular = preprocess_mode in {
            "fixed_rect", "vggt_long_side_crop"
        }
        self.records = {record["sequence_name"]: record for record in records}
        self.load_teacher_gaussians = bool(load_teacher_gaussians)
        builder = UCO3DFrameDataBuilder(
            dataset_root=str(self.data_root),
            load_images=True,
            load_depths=False,
            load_depth_masks=False,
            load_masks=True,
            load_gaussian_splats=False,
            load_sparse_point_clouds=False,
            load_point_clouds=False,
            load_segmented_point_clouds=False,
            mask_images=False,
            box_crop=False,
            # The uCO3D resize helper always preserves aspect ratio and pads.
            # For native rectangular evaluation we instead load the undistorted
            # source frame and resize it explicitly in ``_loaded`` so there is
            # no letterbox canvas presented to VGGT.
            image_height=None if self.native_rectangular else self.image_height,
            image_width=None if self.native_rectangular else self.image_width,
            undistort_loaded_blobs=True,
            apply_alignment=True,
            video_capture_cache_size=8,
        )
        self.dataset = UCO3DDataset(
            frame_data_builder=builder,
            sqlite_metadata_file=str(self.data_root / "metadata.sqlite"),
            pick_sequences=tuple(sorted(self.records)),
        )
        self.teacher_dataset = None
        if self.load_teacher_gaussians:
            teacher_builder = UCO3DFrameDataBuilder(
                dataset_root=str(self.data_root),
                load_images=False,
                load_depths=False,
                load_depth_masks=False,
                load_masks=False,
                load_gaussian_splats=True,
                gaussian_splats_truncate_background=True,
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
            self.teacher_dataset = UCO3DDataset(
                frame_data_builder=teacher_builder,
                sqlite_metadata_file=str(self.data_root / "metadata.sqlite"),
                pick_sequences=tuple(sorted(self.records)),
            )
        self._view_cache: dict[tuple[str, int], dict] = {}

    def _metadata_view(self, sequence: str, frame_number: int) -> dict:
        key = (sequence, int(frame_number))
        if key not in self._view_cache:
            frame = self.dataset.meta[key]
            resize_crop = None
            if self.preprocess_mode == "vggt_long_side_crop":
                source_hw = tuple(
                    int(value) for value in frame.camera.image_size[0].tolist()
                )
                resize_crop = compute_vggt_resize_crop(
                    source_hw,
                    long_side=self.long_side,
                    patch_size=self.patch_size,
                    minimum_short_side=self.minimum_short_side,
                )
            self._view_cache[key] = _view_from_frame(
                frame, frame_number, self.image_size, resize_crop=resize_crop
            )
        return self._view_cache[key]

    def _loaded(self, sequence: str, frame_number: int):
        frame = self.dataset[sequence, int(frame_number)]
        image = frame.image_rgb.float()
        mask = frame.fg_probability[0].float().clamp(0.0, 1.0)
        resize_crop = None
        if self.preprocess_mode == "vggt_long_side_crop":
            resize_crop = compute_vggt_resize_crop(
                tuple(int(value) for value in image.shape[-2:]),
                long_side=self.long_side,
                patch_size=self.patch_size,
                minimum_short_side=self.minimum_short_side,
            )
            image = resize_crop_tensor(
                image, resize_crop, mode="bicubic"
            ).clamp(0.0, 1.0)
            mask = resize_crop_tensor(
                mask[None], resize_crop, mode="nearest"
            )[0].clamp(0.0, 1.0)
            valid = torch.ones(resize_crop.output_hw, dtype=torch.bool)
        elif self.native_rectangular:
            target_hw = (self.image_height, self.image_width)
            image = F.interpolate(
                image[None],
                target_hw,
                mode="bicubic",
                align_corners=False,
                antialias=True,
            )[0].clamp(0.0, 1.0)
            mask = F.interpolate(
                mask[None, None], target_hw, mode="nearest"
            )[0, 0].clamp(0.0, 1.0)
            valid = torch.ones(target_hw, dtype=torch.bool)
        elif frame.mask_crop is None:
            valid = torch.ones_like(mask, dtype=torch.bool)
        else:
            valid = frame.mask_crop[0] >= 0.5
        view = _view_from_frame(
            frame, frame_number, self.image_size, resize_crop=resize_crop
        )
        mask = mask * valid.float()
        return view, image, mask, valid, frame.camera

    def load_sample(
        self,
        record: dict,
        step: int,
        condition_count: int,
        target_count: int,
        policy: str,
    ) -> dict:
        sequence = record["sequence_name"]
        frames = [
            int(value)
            for value in record["geometry_audit"]["selected_frame_numbers"]
        ]
        condition_indices, target_indices = _choose_indices(
            len(frames), condition_count, target_count, step, sequence, policy
        )
        condition_frames = [frames[index] for index in condition_indices]
        target_frames = [frames[index] for index in target_indices]
        conditions = [self._loaded(sequence, frame) for frame in condition_frames]
        targets = [self._loaded(sequence, frame) for frame in target_frames]
        orbit = [self._metadata_view(sequence, frame) for frame in frames]
        condition_images = torch.stack([item[1] for item in conditions])
        target_images = torch.stack([item[1] for item in targets])
        sample = {
            "scene": sequence,
            "input": condition_images,
            "condition_gt": condition_images,
            "condition_mask": torch.stack([item[2] for item in conditions]),
            "target_gt": target_images,
            "target_mask": torch.stack([item[2] for item in targets]),
            "valid": torch.stack([item[3] for item in conditions]),
            "target_valid": torch.stack([item[3] for item in targets]),
            "condition_views": [item[0] for item in conditions],
            "target_views": [item[0] for item in targets],
            "orbit_views": orbit,
            "policy": policy,
            "condition_count": condition_count,
            "source": "uco3d_vggt360_v1",
            "preprocess_mode": self.preprocess_mode,
            "input_hw": list(condition_images.shape[-2:]),
        }
        if self.teacher_dataset is not None:
            teacher_frame = self.teacher_dataset[sequence, int(target_frames[0])]
            teacher = teacher_frame.sequence_gaussian_splats
            sample["condition_uco3d_cameras"] = [item[4] for item in conditions]
            sample["target_uco3d_cameras"] = [item[4] for item in targets]
            # A small subset of otherwise valid uCO3D sequences has no
            # released object Gaussian.  Keep those scenes in the frozen RGB
            # training protocol and mark the Teacher term unavailable instead
            # of dropping the scene or aborting the whole run.
            teacher_available = teacher is not None and len(teacher) > 0
            sample["teacher_gaussian_available"] = teacher_available
            if teacher_available:
                sample["teacher_object_gaussians"] = teacher
        return sample
