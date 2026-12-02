from __future__ import annotations

import torch

from full_gaussian_completion_v2 import (
    SPLIT_COUNTS, UnifiedFullGaussianModel, build_visible_sim3_frame,
    canonicalise_gaussians, decanonicalise_gaussians,
    canonicalise_camera_extrinsics,
    gaussian_evidence_features,
)


def _visible(batch=2, count=24):
    torch.manual_seed(7)
    rotation = torch.randn(batch, count, 4)
    rotation = rotation / rotation.norm(dim=-1, keepdim=True)
    return {
        "xyz": torch.randn(batch, count, 3) * 0.4,
        "scale": torch.rand(batch, count, 3) * 0.03 + 0.01,
        "rotation": rotation,
        "opacity": torch.rand(batch, count, 1) * 0.5 + 0.4,
        "color": torch.rand(batch, count, 3),
    }


def test_reference_sim3_roundtrip_and_shared_rule():
    visible = _visible()
    matrix = torch.eye(4)[None].repeat(2, 1, 1)
    matrix[:, :3, 3] = torch.tensor([[0.2, -0.1, 1.0], [-0.3, 0.2, 1.5]])
    confidence = torch.linspace(0.2, 1.0, visible["xyz"].shape[1])[None, :, None].repeat(2, 1, 1)
    frame_a = build_visible_sim3_frame(visible["xyz"], matrix, visible["opacity"], confidence)
    frame_b = build_visible_sim3_frame(visible["xyz"].clone(), matrix.clone(), visible["opacity"].clone(), confidence.clone())
    assert torch.allclose(frame_a.centre, frame_b.centre)
    assert torch.allclose(frame_a.radius, frame_b.radius)
    restored = decanonicalise_gaussians(canonicalise_gaussians(visible, frame_a), frame_a)
    assert torch.allclose(restored["xyz"], visible["xyz"], atol=2e-6)
    assert torch.allclose(restored["scale"], visible["scale"], atol=2e-6)


def test_canonical_camera_projection_is_invariant():
    visible = _visible(batch=1, count=24)
    first = torch.eye(4)[None]
    first[:, :3, 3] = torch.tensor([[0.2, -0.1, 2.0]])
    frame = build_visible_sim3_frame(
        visible["xyz"], first, visible["opacity"]
    )
    targets = torch.tensor([[[
        [1.0, 0.0, 0.0, -0.3],
        [0.0, 1.0, 0.0, 0.2],
        [0.0, 0.0, 1.0, 2.5],
    ]]])
    canonical_targets = canonicalise_camera_extrinsics(targets, frame)
    canonical_xyz = frame.canonicalise_xyz(visible["xyz"])
    world_camera = torch.matmul(
        torch.cat((visible["xyz"], torch.ones_like(visible["xyz"][..., :1])), -1),
        targets[:, 0].transpose(-1, -2),
    )
    canonical_camera = torch.matmul(
        torch.cat((canonical_xyz, torch.ones_like(canonical_xyz[..., :1])), -1),
        canonical_targets[:, 0].transpose(-1, -2),
    )
    assert torch.allclose(
        world_camera[..., :2] / world_camera[..., 2:3],
        canonical_camera[..., :2] / canonical_camera[..., 2:3],
        atol=2e-6,
    )


def test_unified_decoder_shapes_bounds_and_splits():
    visible = _visible(batch=1, count=20)
    one = torch.ones(1, 20, 1)
    evidence = gaussian_evidence_features(visible, one, one, one, one)
    image_evidence = torch.randn(1, 20, 32)
    model = UnifiedFullGaussianModel(
        query_count=16, hidden_dim=64, heads=4, depth=2, image_dim=32
    )
    model.eval(); result = model(visible, evidence, image_evidence, hard_split=True)
    assert result["xyz"].shape == (1, 20 + 16 * 8, 3)
    assert result["rotation"].shape == (1, 20 + 16 * 8, 4)
    assert torch.isfinite(result["xyz"]).all() and (result["scale"] > 0).all()
    assert result["opacity"].min() >= 0 and result["opacity"].max() <= 1
    assert (result["xyz"][:, :20] - visible["xyz"]).abs().max() <= model.visible_xyz_limit + 1e-6
    allowed = torch.tensor(SPLIT_COUNTS, dtype=result["selected_count"].dtype)
    assert torch.isin(result["selected_count"].cpu(), allowed).all()


def test_forward_backward_is_finite_and_completion_is_active():
    visible = _visible(batch=1, count=12)
    one = torch.ones(1, 12, 1)
    evidence = gaussian_evidence_features(visible, one, one, one, one)
    image_evidence = torch.randn(1, 12, 32)
    model = UnifiedFullGaussianModel(
        query_count=12, hidden_dim=64, heads=4, depth=2, image_dim=32
    )
    model.train(); result = model(
        visible, evidence, image_evidence, hard_split=False
    )
    loss = result["xyz"].square().mean() + result["scale"].mean() + result["opacity"].mean() + result["split_logits"].square().mean()
    loss.backward()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients and all(torch.isfinite(gradient).all() for gradient in gradients)
    assert float(result["opacity"][:, int(result["visible_count"]):].mean()) > 0.01
