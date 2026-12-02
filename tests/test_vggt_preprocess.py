import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vggt_preprocess import compute_vggt_resize_crop, transform_intrinsics


def test_landscape_long_side_resize_is_patch_aligned():
    transform = compute_vggt_resize_crop((1080, 1920))
    assert transform.resized_hw == (291, 518)
    assert transform.output_hw == (280, 518)
    assert transform.crop_top == 5
    assert transform.crop_left == 0


def test_portrait_orientation_is_preserved():
    transform = compute_vggt_resize_crop((1920, 1080))
    assert transform.resized_hw == (518, 291)
    assert transform.output_hw == (518, 280)
    assert transform.crop_top == 0
    assert transform.crop_left == 5


def test_intrinsics_follow_resize_and_crop():
    transform = compute_vggt_resize_crop((1080, 1920))
    intrinsic = torch.tensor(
        [[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]]
    )
    output = transform_intrinsics(intrinsic, transform)
    assert torch.allclose(output[0, 0], torch.tensor(1000.0 * 518 / 1920))
    assert torch.allclose(output[1, 1], torch.tensor(1000.0 * 291 / 1080))
    assert torch.allclose(output[0, 2], torch.tensor(259.0))
    assert torch.allclose(output[1, 2], torch.tensor(540.0 * 291 / 1080 - 5.0))

