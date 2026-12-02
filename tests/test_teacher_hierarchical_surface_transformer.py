import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from teacher_hierarchical_surface_transformer import (
    TeacherHierarchicalSurfaceTransformer,
)


def build_small_model():
    return TeacherHierarchicalSurfaceTransformer(
        point_feature_dim=13,
        model_dim=32,
        latent_tokens=4,
        coarse_resolution=3,
        children_per_axis=2,
        grid_extent=1.5,
        heads=4,
        latent_depth=1,
        decoder_depth=1,
    )


def test_hierarchical_child_indices_form_exact_global_permutation():
    model = build_small_model()
    count = model.fine_resolution ** 3
    assert torch.equal(
        torch.sort(model.hierarchical_to_global).values,
        torch.arange(count),
    )
    hierarchical = torch.arange(count)
    global_order = hierarchical[model.global_to_hierarchical]
    assert torch.equal(
        global_order[model.hierarchical_to_global], hierarchical
    )


def test_fine_centers_match_global_xyz_flattening_exactly():
    model = build_small_model()
    resolution = model.fine_resolution
    voxel_size = 2.0 * model.grid_extent / resolution
    axis = torch.linspace(
        -model.grid_extent + voxel_size / 2.0,
        model.grid_extent - voxel_size / 2.0,
        resolution,
    )
    expected = torch.stack(
        torch.meshgrid(axis, axis, axis, indexing="ij"), dim=-1
    ).reshape(-1, 3)
    torch.testing.assert_close(model.fine_centers, expected, rtol=0, atol=1e-7)


def test_center_voxelization_recovers_the_global_index():
    model = build_small_model()
    resolution = model.fine_resolution
    coordinates = torch.floor(
        (model.fine_centers + model.grid_extent)
        / (2.0 * model.grid_extent)
        * resolution
    ).long().clamp(0, resolution - 1)
    recovered = (
        coordinates[:, 0] * resolution * resolution
        + coordinates[:, 1] * resolution
        + coordinates[:, 2]
    )
    assert torch.equal(recovered, torch.arange(resolution ** 3))


def test_appearance_loss_does_not_backpropagate_into_geometry_encoder():
    model = build_small_model()
    prediction = model(torch.randn(2, 32, 13))
    assert prediction["rgb"].shape == (2, model.fine_resolution ** 3, 3)
    prediction["rgb"].mean().backward()
    assert any(
        parameter.grad is not None
        for parameter in model.appearance_point_embed.parameters()
    )
    assert all(
        parameter.grad is None
        for parameter in model.geometry_point_embed.parameters()
    )
