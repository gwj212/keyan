"""Aspect-preserving VGGT resize/crop utilities.

VGGT was trained by resizing the long image side to 518 pixels and then
centre-cropping the short side to a multiple of the 14-pixel patch size.  The
crop is deliberately small; unlike square letterboxing it does not introduce
a large synthetic canvas, and unlike a 518x518 centre crop it does not discard
nearly half of a 16:9 frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class VGGTResizeCrop:
    source_hw: tuple[int, int]
    resized_hw: tuple[int, int]
    output_hw: tuple[int, int]
    crop_top: int
    crop_left: int
    scale_y: float
    scale_x: float


def compute_vggt_resize_crop(
    source_hw: tuple[int, int],
    long_side: int = 518,
    patch_size: int = 14,
    minimum_short_side: int = 168,
) -> VGGTResizeCrop:
    """Return the deterministic inference counterpart of VGGT preprocessing."""

    source_h, source_w = (int(source_hw[0]), int(source_hw[1]))
    if source_h <= 0 or source_w <= 0:
        raise ValueError(f"invalid source image size: {source_hw}")
    if long_side % patch_size:
        raise ValueError("long_side must be divisible by patch_size")
    if minimum_short_side % patch_size:
        raise ValueError("minimum_short_side must be divisible by patch_size")

    isotropic_scale = float(long_side) / float(max(source_h, source_w))
    if source_h >= source_w:
        resized_h = int(long_side)
        resized_w = max(1, int(round(source_w * isotropic_scale)))
    else:
        resized_w = int(long_side)
        resized_h = max(1, int(round(source_h * isotropic_scale)))

    output_h = (resized_h // patch_size) * patch_size
    output_w = (resized_w // patch_size) * patch_size
    short_side = min(output_h, output_w)
    if short_side < minimum_short_side:
        raise ValueError(
            "resized short side falls outside the VGGT training range: "
            f"source={source_hw}, resized={(resized_h, resized_w)}, "
            f"cropped={(output_h, output_w)}, minimum={minimum_short_side}"
        )

    crop_top = (resized_h - output_h) // 2
    crop_left = (resized_w - output_w) // 2
    return VGGTResizeCrop(
        source_hw=(source_h, source_w),
        resized_hw=(resized_h, resized_w),
        output_hw=(output_h, output_w),
        crop_top=crop_top,
        crop_left=crop_left,
        scale_y=float(resized_h) / float(source_h),
        scale_x=float(resized_w) / float(source_w),
    )


def resize_crop_tensor(
    value: torch.Tensor,
    transform: VGGTResizeCrop,
    *,
    mode: str,
) -> torch.Tensor:
    """Resize a CHW tensor and apply the transform's centred patch crop."""

    if value.ndim != 3:
        raise ValueError(f"expected CHW tensor, got {tuple(value.shape)}")
    kwargs = {"mode": mode}
    if mode in {"bilinear", "bicubic"}:
        kwargs.update({"align_corners": False, "antialias": True})
    resized = F.interpolate(value[None].float(), transform.resized_hw, **kwargs)[0]
    top, left = transform.crop_top, transform.crop_left
    height, width = transform.output_hw
    return resized[:, top : top + height, left : left + width]


def transform_intrinsics(
    intrinsics: torch.Tensor,
    transform: VGGTResizeCrop,
) -> torch.Tensor:
    """Apply the exact resize and crop to an OpenCV 3x3 intrinsic matrix."""

    if intrinsics.shape[-2:] != (3, 3):
        raise ValueError(f"expected (...,3,3) intrinsics, got {intrinsics.shape}")
    matrix = intrinsics.new_tensor(
        [
            [transform.scale_x, 0.0, -float(transform.crop_left)],
            [0.0, transform.scale_y, -float(transform.crop_top)],
            [0.0, 0.0, 1.0],
        ]
    )
    return matrix @ intrinsics

