import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.obbdeim.postprocessor import OBBPostProcessor


def test_obb_postprocessor_selects_topk_and_scales_to_image():
    post = OBBPostProcessor(num_classes=2, use_focal_loss=True, num_top_queries=2, angle_factor=math.pi)
    outputs = {
        "pred_logits": torch.tensor([[[10.0, -10.0], [-10.0, 8.0], [0.0, 0.0]]]),
        "pred_boxes": torch.tensor(
            [[[0.5, 0.5, 0.2, 0.1, 0.0], [0.25, 0.25, 0.1, 0.2, 0.5], [0.0, 0.0, 0.1, 0.1, 0.0]]]
        ),
    }

    result = post(outputs, torch.tensor([[100.0, 200.0]]))[0]

    assert result["labels"].tolist() == [0, 1]
    assert result["boxes"].shape == (2, 5)
    assert torch.allclose(result["boxes"][0], torch.tensor([50.0, 100.0, 20.0, 20.0, 0.0]))
    assert torch.allclose(result["boxes"][1, 4], torch.tensor(math.pi / 2))


def test_obb_postprocessor_filters_predictions_below_default_score_threshold():
    post = OBBPostProcessor(num_classes=1, use_focal_loss=True, num_top_queries=3, angle_factor=math.pi)
    outputs = {
        "pred_logits": torch.tensor([[[-8.0], [0.0], [2.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0]] * 3]),
    }

    result = post(outputs, torch.tensor([[100.0, 200.0]]))[0]

    assert result["scores"].shape[0] == 2
    assert torch.all(result["scores"] > 0.001)
    assert result["labels"].shape[0] == 2
    assert result["boxes"].shape[0] == 2


def test_obb_postprocessor_inverts_resize_pad():
    post = OBBPostProcessor(num_classes=1, use_focal_loss=True, num_top_queries=1, angle_factor=math.pi)
    outputs = {
        "pred_logits": torch.tensor([[[10.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.25, 0.25]]]),
    }
    resize_pad = {
        "padding": torch.tensor([[0.0, 2.0, 0.0, 2.0]]),
        "size": torch.tensor([[8.0, 8.0]]),
    }

    result = post(outputs, torch.tensor([[8.0, 4.0]]), resize_pad=resize_pad)[0]

    assert torch.allclose(result["boxes"][0], torch.tensor([4.0, 2.0, 4.0, 2.0, math.pi / 4]))
