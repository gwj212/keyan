import torch

from src.completion_head import ObjectCompletionHead, ObjectFrame


def test_variable_cardinality_and_shapes():
    torch.manual_seed(7)
    head = ObjectCompletionHead(token_dim=32, query_dim=16, query_count=24, memory_side=4)
    frame = ObjectFrame(
        centre=torch.tensor([1.0, 2.0, 3.0]),
        radius=torch.tensor(2.0),
        base_scale=torch.tensor([0.01, 0.02, 0.03]),
    )
    for views in (1, 2, 4, 7):
        output = head(torch.randn(1, views, 49, 32), frame)
        assert output["xyz"].shape == (24, 3)
        assert output["rotation"].shape == (24, 4)
        assert output["opacity"].shape == (24, 1)
        assert torch.isfinite(output["xyz"]).all()
        assert (output["scale"] > 0).all()
        assert (output["opacity"] >= 0).all() and (output["opacity"] <= 0.8).all()

