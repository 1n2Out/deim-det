import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.obbdeim.matcher as matcher_module
from engine.obbdeim.box_ops import batch_probiou, normalized_obb_to_pixel
from engine.obbdeim.matcher import OBBHungarianMatcher
from scipy.optimize import linear_sum_assignment


def test_obb_matcher_matches_clear_prediction_to_target():
    matcher = OBBHungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_probiou": 2},
        angle_factor=math.pi,
    )
    outputs = {
        "pred_logits": torch.tensor([[[5.0, -5.0], [-5.0, 5.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0], [0.1, 0.1, 0.2, 0.1, 0.0]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    indices = matcher(outputs, targets)["indices"][0]

    assert indices[0].tolist() == [0]
    assert indices[1].tolist() == [0]


def test_obb_matcher_handles_empty_targets():
    matcher = OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_bbox": 1, "cost_probiou": 1})
    outputs = {
        "pred_logits": torch.zeros(1, 2, 2),
        "pred_boxes": torch.zeros(1, 2, 5),
    }
    targets = [{"labels": torch.zeros(0, dtype=torch.int64), "boxes": torch.zeros(0, 5)}]

    indices = matcher(outputs, targets)["indices"][0]

    assert indices[0].numel() == 0
    assert indices[1].numel() == 0


def test_obb_matcher_defaults_to_bbox_and_probiou_costs():
    matcher = OBBHungarianMatcher()

    assert matcher.cost_class == 2
    assert matcher.cost_bbox == 5
    assert matcher.cost_probiou == 2


def test_obb_matcher_bbox_prefers_geometrically_matching_box():
    matcher = OBBHungarianMatcher(
        weight_dict={"cost_class": 0, "cost_bbox": 5, "cost_probiou": 0},
        angle_factor=math.pi,
    )
    outputs = {
        "pred_logits": torch.zeros(1, 2, 1),
        "pred_boxes": torch.tensor([[[0.2, 0.2, 0.2, 0.1, 0.0], [0.7, 0.7, 0.2, 0.1, 0.0]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.7, 0.7, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    indices = matcher(outputs, targets)["indices"][0]

    assert indices[0].tolist() == [1]


def test_obb_matcher_probiou_prefers_geometrically_matching_box():
    matcher = OBBHungarianMatcher(
        weight_dict={"cost_class": 0, "cost_bbox": 0, "cost_probiou": 2},
        angle_factor=math.pi,
    )
    outputs = {
        "pred_logits": torch.zeros(1, 2, 1),
        "pred_boxes": torch.tensor([[[0.2, 0.2, 0.2, 0.1, 0.0], [0.7, 0.7, 0.2, 0.1, 0.0]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.7, 0.7, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    indices = matcher(outputs, targets)["indices"][0]

    assert indices[0].tolist() == [1]


def _make_multi_image_outputs_and_targets():
    outputs = {
        "pred_logits": torch.tensor(
            [
                [[2.0], [-1.0], [0.5]],
                [[-0.2], [1.8], [0.1]],
            ],
            dtype=torch.float32,
        ),
        "pred_boxes": torch.tensor(
            [
                [
                    [0.50, 0.50, 0.20, 0.20, 0.00],
                    [0.10, 0.10, 0.15, 0.10, 0.10],
                    [0.70, 0.70, 0.10, 0.15, 0.20],
                ],
                [
                    [0.20, 0.25, 0.15, 0.20, 0.30],
                    [0.55, 0.55, 0.25, 0.15, 0.10],
                    [0.80, 0.20, 0.12, 0.12, 0.00],
                ],
            ],
            dtype=torch.float32,
        ),
    }
    targets = [
        {
            "labels": torch.tensor([0, 0], dtype=torch.long),
            "boxes": torch.tensor(
                [[0.49, 0.51, 0.20, 0.20, 0.00], [0.72, 0.69, 0.10, 0.16, 0.20]],
                dtype=torch.float32,
            ),
            "orig_size": torch.tensor([640, 640], dtype=torch.float32),
        },
        {
            "labels": torch.tensor([0], dtype=torch.long),
            "boxes": torch.tensor([[0.56, 0.55, 0.24, 0.15, 0.10]], dtype=torch.float32),
            "orig_size": torch.tensor([800, 600], dtype=torch.float32),
        },
    ]
    return outputs, targets


def _legacy_full_matrix_indices(matcher, outputs, targets):
    bs, num_queries = outputs["pred_logits"].shape[:2]
    sizes = [len(v["boxes"]) for v in targets]
    out_prob_all = outputs["pred_logits"].flatten(0, 1)
    out_prob = out_prob_all.sigmoid() if matcher.use_focal_loss else out_prob_all.softmax(-1)
    out_bbox = outputs["pred_boxes"].flatten(0, 1)
    tgt_ids = torch.cat([v["labels"] for v in targets])
    tgt_bbox = torch.cat([v["boxes"] for v in targets])

    if matcher.use_focal_loss:
        out_prob = out_prob[:, tgt_ids]
        neg_cost_class = (1 - matcher.alpha) * (out_prob ** matcher.gamma) * (-(1 - out_prob + 1e-8).log())
        pos_cost_class = matcher.alpha * ((1 - out_prob) ** matcher.gamma) * (-(out_prob + 1e-8).log())
        cost_class = pos_cost_class - neg_cost_class
    else:
        cost_class = -out_prob[:, tgt_ids]

    cost_bbox = torch.cdist(out_bbox[..., :4], tgt_bbox[..., :4], p=1)
    pred_chunks = out_bbox.view(bs, num_queries, 5)
    probiou_rows = []
    for pred in pred_chunks:
        probiou_blocks = []
        for target in targets:
            image_size = matcher._target_size(target, pred.device, pred.dtype)
            pred_pixel = normalized_obb_to_pixel(pred, image_size, matcher.angle_factor)
            tgt_pixel = normalized_obb_to_pixel(target["boxes"].to(pred.device, pred.dtype), image_size, matcher.angle_factor)
            probiou_blocks.append(-batch_probiou(pred_pixel, tgt_pixel))
        probiou_rows.append(torch.cat(probiou_blocks, dim=1))
    cost_probiou = torch.cat(probiou_rows, dim=0)

    cost = matcher.cost_bbox * cost_bbox + matcher.cost_class * cost_class + matcher.cost_probiou * cost_probiou
    cost = torch.nan_to_num(cost, nan=1.0, posinf=1e6, neginf=-1e6).view(bs, num_queries, -1).cpu()
    return [
        (
            torch.as_tensor(i, dtype=torch.int64),
            torch.as_tensor(j, dtype=torch.int64),
        )
        for i, j in [linear_sum_assignment(c[i]) for i, c in enumerate(cost.split(sizes, -1))]
    ]


def test_obb_matcher_matches_legacy_full_matrix_indices_for_multi_image_batch():
    matcher = OBBHungarianMatcher()
    outputs, targets = _make_multi_image_outputs_and_targets()

    expected = _legacy_full_matrix_indices(matcher, outputs, targets)
    actual = matcher(outputs, targets)["indices"]

    assert len(actual) == len(expected)
    for actual_pair, expected_pair in zip(actual, expected):
        assert torch.equal(actual_pair[0].cpu(), expected_pair[0])
        assert torch.equal(actual_pair[1].cpu(), expected_pair[1])


def test_obb_matcher_only_computes_probiou_for_targets_from_same_image(monkeypatch):
    matcher = OBBHungarianMatcher(weight_dict={"cost_class": 0, "cost_bbox": 0, "cost_probiou": 1})
    outputs, targets = _make_multi_image_outputs_and_targets()
    calls = []

    def fake_batch_probiou(obb1, obb2, eps=1e-7):
        del eps
        calls.append((obb1.shape[0], obb2.shape[0]))
        return obb1.new_zeros((obb1.shape[0], obb2.shape[0]))

    monkeypatch.setattr(matcher_module, "batch_probiou", fake_batch_probiou)

    matcher(outputs, targets)

    assert calls == [(3, 2), (3, 1)]
