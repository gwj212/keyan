from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from teacher_3d_complement import ordered_multisurface_targets, ordered_parent_selector


def test_ordered_multisurface_targets_are_directional_and_near_to_far():
    directions = torch.tensor(
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    points = torch.tensor(
        [
            [0.80, 0.00, 0.00],
            [0.82, 0.01, 0.00],
            [1.30, 0.00, 0.00],
            [1.32, -0.01, 0.00],
            [0.00, 0.90, 0.00],
        ]
    )
    scale = torch.full((len(points),), -4.0)
    opacity = torch.ones(len(points))
    targets = ordered_multisurface_targets(
        points, scale, opacity, directions, slots=2, minimum_log_gap=0.10
    )

    assert targets["occupancy"][0].tolist() == [1.0, 1.0]
    assert targets["radius"][0, 0] < targets["radius"][0, 1]
    assert 0.79 < float(targets["radius"][0, 0]) < 0.84
    assert 1.28 < float(targets["radius"][0, 1]) < 1.34
    assert targets["occupancy"][1].tolist() == [1.0, 0.0]
    assert targets["occupancy"][2].tolist() == [0.0, 0.0]
    assert float(targets["angular_error_degrees"].max()) < 1.0


def test_ordered_parent_selector_excludes_density_children():
    selector = ordered_parent_selector({
        "is_independent": torch.tensor([False, True, True, True, True]),
        "is_density_child": torch.tensor([False, False, False, True, True]),
    })
    assert selector.tolist() == [False, True, True, False, False]


if __name__ == "__main__":
    test_ordered_multisurface_targets_are_directional_and_near_to_far()
    test_ordered_parent_selector_excludes_density_children()
    print("ordered_target_unit_ok")
