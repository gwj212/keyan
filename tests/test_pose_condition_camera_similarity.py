"""Synthetic checks for the pose-constrained uCO3D-to-VGGT Sim(3)."""

from __future__ import annotations

from pathlib import Path
import sys

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from train_anisotropic_real_k import (  # noqa: E402
    camera_centres,
    pose_constrained_camera_similarity,
)


def rotation_z(angle: float) -> torch.Tensor:
    value = torch.tensor(angle, dtype=torch.float64)
    cosine, sine = torch.cos(value), torch.sin(value)
    return torch.stack((
        torch.stack((cosine, -sine, value.new_zeros(()))),
        torch.stack((sine, cosine, value.new_zeros(()))),
        torch.tensor((0.0, 0.0, 1.0), dtype=torch.float64),
    ))


def extrinsics(rotations: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    translations = -(rotations @ centres[..., None]).squeeze(-1)
    return torch.cat((rotations, translations[..., None]), dim=-1)


def make_case(count: int):
    data_centres = torch.tensor(
        ((0.0, 0.0, 3.0), (1.0, 0.2, 3.2), (-0.4, 1.1, 2.8), (0.8, -0.7, 3.4)),
        dtype=torch.float64,
    )[:count]
    data_rotations = torch.stack(
        tuple(rotation_z(0.05 * index) for index in range(count))
    )
    data_object_centre = torch.zeros(3, dtype=torch.float64)
    gauge_rotation = rotation_z(0.37)
    gauge_scale = torch.tensor(1.7, dtype=torch.float64)
    gauge_translation = torch.tensor((0.3, -0.8, 1.2), dtype=torch.float64)
    predicted_centres = (
        gauge_scale * (data_centres @ gauge_rotation.T) + gauge_translation
    )
    predicted_rotations = data_rotations @ gauge_rotation.T
    predicted_object_centre = (
        gauge_scale * (data_object_centre @ gauge_rotation.T) + gauge_translation
    )
    return (
        extrinsics(predicted_rotations, predicted_centres),
        extrinsics(data_rotations, data_centres),
        data_object_centre,
        predicted_object_centre,
        gauge_rotation,
        gauge_scale,
        gauge_translation,
    )


def check_case(count: int):
    predicted, data, data_centre, predicted_centre, q, scale, translation = (
        make_case(count)
    )
    fitted_q, fitted_scale, fitted_translation, _, _ = (
        pose_constrained_camera_similarity(
            predicted, data, data_centre, predicted_centre
        )
    )
    assert torch.allclose(fitted_q, q, atol=1e-8)
    assert torch.allclose(fitted_scale, scale, atol=1e-8)
    assert torch.allclose(fitted_translation, translation, atol=1e-8)

    data_centres = camera_centres(data)
    mapped_centres = fitted_scale * (data_centres @ fitted_q.T) + fitted_translation
    assert torch.allclose(mapped_centres, camera_centres(predicted), atol=1e-8)
    mapped_rotations = data[:, :3, :3] @ fitted_q.T
    assert torch.allclose(mapped_rotations, predicted[:, :3, :3], atol=1e-8)


def test_k1_pose_constrained_similarity():
    check_case(1)


def test_k2_pose_constrained_similarity():
    check_case(2)


def test_k4_pose_constrained_similarity():
    check_case(4)

