import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.box_ops import batch_dice_loss, batch_sigmoid_ce_loss
from engine.deim.matcher import HungarianMatcher


def _make_matcher_epoch_case():
    outputs = {
        "pred_logits": torch.tensor(
            [[[0.0104, 2.0554], [-2.2440, 1.0055]]],
            dtype=torch.float32,
        ),
        "pred_boxes": torch.tensor(
            [[[0.50, 0.50, 0.20, 0.20], [0.50, 0.50, 0.20, 0.20]]],
            dtype=torch.float32,
        ),
    }
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": torch.tensor(
                [[0.50, 0.50, 0.20, 0.20], [0.50, 0.50, 0.20, 0.20]],
                dtype=torch.float32,
            ),
        }
    ]
    return outputs, targets


def _matched_columns(matcher, outputs, targets, epoch):
    result = matcher(outputs, targets, epoch=epoch)["indices"][0][1]
    return result.tolist()


def test_matcher_keeps_focal_cost_before_no_weight_vfl_epoch():
    outputs, targets = _make_matcher_epoch_case()
    matcher = HungarianMatcher(
        weight_dict={"cost_class": 1, "cost_bbox": 0, "cost_giou": 0},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    criterion = DEIMCriterion(
        matcher=matcher,
        weight_dict={},
        losses=["vfl"],
        num_classes=2,
        no_weight_vfl_epoch=10,
    )

    criterion.set_epoch(9)
    assert matcher.epoch == 9
    assert _matched_columns(matcher, outputs, targets, epoch=9) == [1, 0]


def test_matcher_keeps_focal_cost_at_no_weight_vfl_epoch():
    outputs, targets = _make_matcher_epoch_case()
    matcher = HungarianMatcher(
        weight_dict={"cost_class": 1, "cost_bbox": 0, "cost_giou": 0},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    criterion = DEIMCriterion(
        matcher=matcher,
        weight_dict={},
        losses=["vfl"],
        num_classes=2,
        no_weight_vfl_epoch=10,
    )

    criterion.set_epoch(10)
    assert matcher.epoch == 10
    assert _matched_columns(matcher, outputs, targets, epoch=10) == [1, 0]


def test_batch_mask_losses_return_pairwise_matrix():
    inputs = torch.tensor([[10.0, -10.0], [-10.0, 10.0]], dtype=torch.float32)
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)

    ce = batch_sigmoid_ce_loss(inputs, targets)
    dice = batch_dice_loss(inputs, targets)

    assert ce.shape == (2, 2)
    assert dice.shape == (2, 2)
    assert ce[0, 0] < ce[0, 1]
    assert dice[0, 0] < dice[0, 1]


def test_matcher_uses_mask_cost_for_segmentation_assignment():
    outputs = {
        "pred_logits": torch.zeros(1, 2, 2),
        "pred_boxes": torch.tensor(
            [[[0.50, 0.50, 0.20, 0.20], [0.50, 0.50, 0.20, 0.20]]],
            dtype=torch.float32,
        ),
        "pred_masks": torch.tensor(
            [
                [
                    [[10.0, 10.0], [-10.0, -10.0]],
                    [[-10.0, -10.0], [10.0, 10.0]],
                ]
            ],
            dtype=torch.float32,
        ),
    }
    targets = [
        {
            "labels": torch.tensor([0, 0], dtype=torch.int64),
            "boxes": torch.tensor(
                [[0.50, 0.50, 0.20, 0.20], [0.50, 0.50, 0.20, 0.20]],
                dtype=torch.float32,
            ),
            "masks": torch.tensor(
                [
                    [[1.0, 1.0], [0.0, 0.0]],
                    [[0.0, 0.0], [1.0, 1.0]],
                ],
                dtype=torch.float32,
            ),
        }
    ]
    matcher = HungarianMatcher(
        weight_dict={
            "cost_class": 0,
            "cost_bbox": 0,
            "cost_giou": 0,
            "cost_mask_ce": 1,
            "cost_mask_dice": 1,
        },
        mask_point_sample_ratio=1,
    )

    indices = matcher(outputs, targets, epoch=0)["indices"][0]

    assert indices[0].tolist() == [0, 1]
    assert indices[1].tolist() == [0, 1]


def test_matcher_without_masks_keeps_detection_only_path_when_mask_configured():
    outputs, targets = _make_matcher_epoch_case()
    matcher = HungarianMatcher(
        weight_dict={
            "cost_class": 1,
            "cost_bbox": 0,
            "cost_giou": 0,
            "cost_mask_ce": 1,
            "cost_mask_dice": 1,
        },
        use_focal_loss=True,
        mask_point_sample_ratio=1,
    )

    assert _matched_columns(matcher, outputs, targets, epoch=0) == [1, 0]


def test_matcher_change_branch_uses_mask_cost_for_segmentation_assignment():
    outputs = {
        "pred_logits": torch.zeros(1, 2, 2),
        "pred_boxes": torch.tensor(
            [[[0.50, 0.50, 0.20, 0.20], [0.50, 0.50, 0.20, 0.20]]],
            dtype=torch.float32,
        ),
        "pred_masks": torch.tensor(
            [
                [
                    [[10.0, 10.0], [-10.0, -10.0]],
                    [[-10.0, -10.0], [10.0, 10.0]],
                ]
            ],
            dtype=torch.float32,
        ),
    }
    targets = [
        {
            "labels": torch.tensor([0, 0], dtype=torch.int64),
            "boxes": torch.tensor(
                [[0.50, 0.50, 0.20, 0.20], [0.50, 0.50, 0.20, 0.20]],
                dtype=torch.float32,
            ),
            "masks": torch.tensor(
                [
                    [[1.0, 1.0], [0.0, 0.0]],
                    [[0.0, 0.0], [1.0, 1.0]],
                ],
                dtype=torch.float32,
            ),
        }
    ]
    matcher = HungarianMatcher(
        weight_dict={
            "cost_class": 0,
            "cost_bbox": 0,
            "cost_giou": 0,
            "cost_mask_ce": 1,
            "cost_mask_dice": 1,
        },
        change_matcher=True,
        matcher_change_epoch=0,
        mask_point_sample_ratio=1,
    )

    indices = matcher(outputs, targets, epoch=0)["indices"][0]

    assert indices[0].tolist() == [0, 1]
    assert indices[1].tolist() == [0, 1]
