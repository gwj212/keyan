import torch

from src.completion_head import ObjectFrame
from src.visibility_complement_field import VisibilityComplementGaussianField, select_branch


def test_unified_field_shapes_and_branches():
    torch.manual_seed(11)
    field = VisibilityComplementGaussianField(
        token_dim=32, query_dim=16, object_query_count=12,
        background_query_count=20, memory_side=4,
    )
    frame = ObjectFrame(
        centre=torch.tensor([0.2, -0.1, 1.0]),
        radius=torch.tensor(0.8),
        base_scale=torch.tensor([0.01, 0.02, 0.03]),
    )
    anchors = torch.randn(20, 3) * 0.1 + torch.tensor([0.2, -0.1, 1.5])
    scales = torch.full((20,), 0.025)
    for views in (1, 2, 4, 8):
        output = field(torch.randn(1, views, 49, 32), frame, anchors, scales)
        assert output["xyz"].shape == (32, 3)
        assert output["branch_id"].tolist() == [0] * 12 + [1] * 20
        assert select_branch(output, 0)["xyz"].shape == (12, 3)
        assert select_branch(output, 1)["xyz"].shape == (20, 3)
        assert torch.isfinite(output["xyz"]).all()
        assert (output["scale"] > 0).all()
        assert ((output["opacity"] >= 0) & (output["opacity"] <= 0.8)).all()


def test_generative_latent_density_growth_contract():
    torch.manual_seed(17)
    field = VisibilityComplementGaussianField(
        token_dim=32,
        query_dim=16,
        object_query_count=12,
        background_query_count=20,
        memory_side=4,
        independent_directional_slots=2,
        generative_latent_dim=8,
        generative_density_children_per_slot=2,
        generative_density_radius_ratio=0.04,
        independent_topk_budget=6,
        generative_density_topk_budget=8,
    )
    frame = ObjectFrame(
        centre=torch.tensor([0.2, -0.1, 1.0]),
        radius=torch.tensor(0.8),
        base_scale=torch.tensor([0.01, 0.02, 0.03]),
    )
    anchors = torch.randn(20, 3) * 0.1 + torch.tensor([0.2, -0.1, 1.5])
    scales = torch.full((20,), 0.025)
    condition = torch.randn(1, 2, 49, 32)
    posterior = torch.randn(1, 4, 49, 32)
    output = field(
        condition,
        frame,
        anchors,
        scales,
        posterior_tokens=posterior,
        sample_latent=True,
    )
    base = 12 + 20
    ordered = 12 * 2
    density = 12 * 2 * 2
    assert output["xyz"].shape == (base + ordered + density, 3)
    assert int(output["is_independent"].sum()) == ordered + density
    assert int(output["is_density_child"].sum()) == density
    assert output["proposal_occupancy_raw"].shape == output["proposal_occupancy"].shape
    parent_selector = output["is_independent"] & ~output["is_density_child"]
    assert (output["proposal_occupancy_raw"][parent_selector] > 0).all()
    assert int(output["independent_selected_count"]) == 6
    assert int(output["density_selected_count"]) == 8
    assert int((output["proposal_occupancy"] > 0).sum()) <= 6 + 8
    assert torch.isfinite(output["generative_latent_kl"])
    assert float(output["generative_latent_kl"]) >= 0.0
    assert float(output["generative_used_posterior"]) == 1.0
    assert torch.isfinite(output["xyz"]).all()
    assert (output["scale"] > 0).all()

    field.eval()
    with torch.no_grad():
        prior_only = field(condition, frame, anchors, scales)
    assert float(prior_only["generative_used_posterior"]) == 0.0
    assert prior_only["xyz"].shape == output["xyz"].shape
