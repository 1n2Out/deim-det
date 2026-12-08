import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.deim.postprocessor import PostProcessor, SegPostProcessor


def test_postprocessor_inverts_resize_pad_letterbox_metadata():
    postprocessor = PostProcessor(num_classes=1, use_focal_loss=True, num_top_queries=1)
    outputs = {
        "pred_logits": torch.tensor([[[10.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.5, 0.25]]]),
    }
    orig_target_sizes = torch.tensor([[8.0, 4.0]])
    resize_pad = {
        "padding": torch.tensor([[0.0, 2.0, 0.0, 2.0]]),
        "size": torch.tensor([[8.0, 8.0]]),
    }

    result = postprocessor(outputs, orig_target_sizes, resize_pad=resize_pad)[0]

    assert torch.allclose(result["boxes"][0], torch.tensor([2.0, 1.0, 6.0, 3.0]))


def test_postprocessor_filters_predictions_below_default_score_threshold():
    postprocessor = PostProcessor(num_classes=1, use_focal_loss=True, num_top_queries=3)
    outputs = {
        "pred_logits": torch.tensor([[[-8.0], [0.0], [2.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 1.0, 1.0]] * 3]),
    }
    orig_target_sizes = torch.tensor([[2.0, 2.0]])

    result = postprocessor(outputs, orig_target_sizes)[0]

    assert result["scores"].shape[0] == 2
    assert torch.all(result["scores"] > 0.001)
    assert result["labels"].shape[0] == 2
    assert result["boxes"].shape[0] == 2


def test_seg_postprocessor_filters_predictions_below_default_score_threshold():
    postprocessor = SegPostProcessor(num_classes=1, use_focal_loss=True, num_top_queries=3)
    outputs = {
        "pred_logits": torch.tensor([[[-8.0], [0.0], [2.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 1.0, 1.0]] * 3]),
        "pred_masks": torch.ones(1, 3, 2, 2),
    }
    orig_target_sizes = torch.tensor([[2.0, 2.0]])

    result = postprocessor(outputs, orig_target_sizes)[0]

    assert result["scores"].shape[0] == 2
    assert torch.all(result["scores"] > 0.001)
    assert result["labels"].shape[0] == 2
    assert result["boxes"].shape[0] == 2
    assert result["masks"].shape[0] == 2


def test_seg_postprocessor_process_mask_crops_boxes_without_per_mask_zeros_like(monkeypatch):
    postprocessor = SegPostProcessor(num_classes=1)
    pred_masks = torch.ones(2, 4, 5)
    boxes = torch.tensor([
        [1.0, 1.0, 4.0, 3.0],
        [-2.0, 0.0, 2.0, 2.0],
    ])
    expected = torch.zeros(2, 4, 5, dtype=torch.bool)
    expected[0, 1:3, 1:4] = True
    expected[1, 0:2, 0:2] = True

    def fail_zeros_like(*args, **kwargs):
        raise AssertionError("process_mask should crop masks without per-instance zeros_like")

    monkeypatch.setattr(torch, "zeros_like", fail_zeros_like)

    result = postprocessor.process_mask(pred_masks, boxes, [5, 4])

    assert torch.equal(result, expected)
