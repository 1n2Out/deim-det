import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.misc.visualizer import plot_sample


def test_plot_sample_draws_5d_obb_targets(tmp_path):
    images = torch.ones(1, 3, 32, 32)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.5, 0.25, 0.0]]),
            "labels": torch.tensor([0]),
        }
    ]
    out_path = tmp_path / "obb_sample.png"

    plot_sample((images, targets), {0: "plane"}, out_path)

    assert out_path.exists()
    assert out_path.stat().st_size > 0
