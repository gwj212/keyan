import sys
from pathlib import Path

import torch


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from unified_gaussian_decoder import UnifiedGaussianAttributeDecoder


def _anchors(count):
    return {
        "xyz": torch.randn(count, 3),
        "rotation": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(count, 1),
        "scale": torch.full((count, 3), 0.01),
        "opacity": torch.full((count, 1), 0.5),
        "color": torch.full((count, 3), 0.4),
    }


def test_zero_initialized_decoder_preserves_both_anchor_sets():
    model = UnifiedGaussianAttributeDecoder(
        visible_token_dim=8, missing_feature_dim=6, hidden_dim=16
    )
    visible = _anchors(3)
    missing = _anchors(4)
    missing["branch_id"] = torch.tensor([0, 0, 1, 1])
    output, missing_output, raw = model(
        visible,
        torch.randn(3, 8),
        missing,
        torch.randn(4, 6),
        centre=torch.zeros(3),
        radius=torch.tensor(1.0),
    )
    for key in ("xyz", "rotation", "scale", "opacity", "color"):
        expected = torch.cat((visible[key], missing[key]))
        assert torch.allclose(output[key], expected, atol=1e-6)
        assert torch.allclose(missing_output[key], missing[key], atol=1e-6)
    assert raw.shape == (7, 14)


def test_one_shared_decoder_receives_gradients_from_visible_and_missing():
    model = UnifiedGaussianAttributeDecoder(
        visible_token_dim=8, missing_feature_dim=6, hidden_dim=16
    )
    visible = _anchors(2)
    missing = _anchors(2)
    missing["branch_id"] = torch.tensor([0, 1])
    output, _, _ = model(
        visible,
        torch.randn(2, 8),
        missing,
        torch.randn(2, 6),
        centre=torch.zeros(3),
        radius=torch.tensor(1.0),
    )
    loss = output["xyz"].sum() + output["opacity"].sum() + output["color"].sum()
    loss.backward()
    assert model.shared_decoder[-1].weight.grad is not None
    assert torch.isfinite(model.shared_decoder[-1].weight.grad).all()


def test_compact_patch_features_preserve_dense_visible_anchors_at_init():
    model = UnifiedGaussianAttributeDecoder(
        visible_token_dim=8, missing_feature_dim=6, hidden_dim=16
    )
    visible = _anchors(5)
    missing = _anchors(2)
    missing["branch_id"] = torch.tensor([0, 1])
    output, _, raw = model(
        visible,
        torch.randn(2, 8),
        missing,
        torch.randn(2, 6),
        centre=torch.zeros(3),
        radius=torch.tensor(1.0),
        visible_feature_index=torch.tensor([0, 0, 0, 1, 1]),
    )
    assert torch.allclose(output["xyz"][:5], visible["xyz"], atol=1e-6)
    assert raw.shape == (7, 14)

