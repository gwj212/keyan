#!/usr/bin/env python3
"""Synthetic checks for condition-camera Sim(3) alignment."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from train_anisotropic_real_k import (  # noqa: E402
    camera_centres,
    condition_camera_similarity,
)


def extrinsics(centres: torch.Tensor, rotations: torch.Tensor) -> torch.Tensor:
    translation = -(rotations @ centres[..., None]).squeeze(-1)
    return torch.cat((rotations, translation[..., None]), dim=-1)


def rotation_z(angle: float) -> torch.Tensor:
    value = torch.tensor(angle)
    cosine, sine = torch.cos(value), torch.sin(value)
    return torch.stack(
        (
            torch.stack((cosine, -sine, value.new_zeros(()))),
            torch.stack((sine, cosine, value.new_zeros(()))),
            value.new_tensor((0.0, 0.0, 1.0)),
        )
    )


def run_case(count: int) -> None:
    source_centres = torch.tensor(
        [[-1.0, 0.0, 2.0], [1.0, 0.2, 2.1], [0.1, 1.1, 1.8], [-0.4, -1.2, 2.2]],
        dtype=torch.float32,
    )[:count]
    source_rotations = torch.eye(3).repeat(count, 1, 1)
    source = extrinsics(source_centres, source_rotations)
    source_object = torch.tensor([0.0, 0.0, 0.0])

    expected_rotation = rotation_z(0.37)
    expected_scale = torch.tensor(0.23)
    expected_translation = torch.tensor([0.4, -0.2, 0.7])
    target_centres = (
        expected_scale * (source_centres @ expected_rotation.T)
        + expected_translation
    )
    target_rotations = source_rotations @ expected_rotation.T
    target = extrinsics(target_centres, target_rotations)
    target_object = (
        expected_scale * (source_object @ expected_rotation.T)
        + expected_translation
    )

    rotation, scale, translation, _, _ = condition_camera_similarity(
        target, source, source_object, target_object
    )
    mapped_centres = scale * (source_centres @ rotation.T) + translation
    assert torch.allclose(mapped_centres, target_centres, atol=2e-4), (
        count,
        mapped_centres,
        target_centres,
    )
    assert torch.allclose(scale, expected_scale, atol=2e-4), (count, scale)
    assert torch.allclose(rotation, expected_rotation, atol=2e-4), (count, rotation)
    mapped = extrinsics(mapped_centres, source_rotations @ rotation.T)
    assert torch.allclose(camera_centres(mapped), target_centres, atol=2e-4)


def main() -> None:
    for count in (1, 2, 3, 4):
        run_case(count)
    print("camera_alignment_condition_sim3_unit_ok")


if __name__ == "__main__":
    main()
