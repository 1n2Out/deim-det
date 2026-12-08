import math
import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.obbdeim.criterion import OBBDEIMCriterion
from engine.obbdeim.matcher import OBBHungarianMatcher


class _DummyMatcher:
    def set_epoch(self, epoch):
        self.epoch = epoch


class _FixedMatcher:
    def __call__(self, outputs, targets, **kwargs):
        del outputs, targets, kwargs
        return {
            "indices": [
                (
                    torch.tensor([0, 1], dtype=torch.int64),
                    torch.tensor([0, 1], dtype=torch.int64),
                )
            ]
        }

    def set_epoch(self, epoch):
        self.epoch = epoch


class _RecordingEmptyMatcher:
    def __call__(self, outputs, targets, **kwargs):
        del targets, kwargs
        self.keys = set(outputs)
        return {"indices": [(torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long))]}


def test_obb_criterion_keeps_o2m_obb_c_out_of_matcher_and_backpropagates():
    from engine.deim.o2m_c import O2MCOBBHead

    matcher = _RecordingEmptyMatcher()
    criterion = OBBDEIMCriterion(
        matcher=matcher,
        weight_dict={"loss_o2m_obb_c": 1},
        losses=[],
        num_classes=2,
        angle_factor=math.pi,
    )
    head = O2MCOBBHead(feat_channels=[8], feat_strides=[8], num_classes=2)
    outputs = {
        "pred_logits": torch.zeros(1, 1, 2),
        "pred_boxes": torch.zeros(1, 1, 5),
        "o2m_obb_c": head([torch.randn(1, 8, 4, 4)]),
    }
    targets = [{"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.2, 0.1]])}]

    losses = criterion(outputs, targets)

    assert "o2m_obb_c" not in matcher.keys
    assert torch.isfinite(losses["loss_o2m_obb_c"])
    losses["loss_o2m_obb_c"].backward()
    assert any(parameter.grad is not None for parameter in head.parameters())


def _fake_outputs():
    logits = torch.tensor([[[4.0, -4.0], [-4.0, 4.0]]])
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0], [0.2, 0.2, 0.2, 0.1, 0.2]]])
    return {
        "pred_logits": logits.clone(),
        "pred_boxes": boxes.clone(),
        "aux_outputs": [{"pred_logits": logits.clone(), "pred_boxes": boxes.clone()}],
        "pre_outputs": {"pred_logits": logits.clone(), "pred_boxes": boxes.clone()},
        "dn_outputs": [{"pred_logits": logits[:, :1].clone(), "pred_boxes": boxes[:, :1].clone()}],
        "dn_pre_outputs": {"pred_logits": logits[:, :1].clone(), "pred_boxes": boxes[:, :1].clone()},
        "dn_meta": {
            "dn_positive_idx": (torch.tensor([0], dtype=torch.int64),),
            "dn_num_group": 1,
            "dn_num_split": [1, 2],
        },
    }


def test_obb_criterion_returns_finite_losses_for_aux_pre_and_dn():
    matcher = OBBHungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_probiou": 2},
        angle_factor=math.pi,
    )
    criterion = OBBDEIMCriterion(
        matcher=matcher,
        weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_probiou": 2},
        losses=["vfl", "boxes"],
        num_classes=2,
        angle_factor=math.pi,
    )
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    losses = criterion(_fake_outputs(), targets)

    assert "loss_vfl" in losses
    assert "loss_probiou" in losses
    assert "loss_bbox_aux_0" in losses
    assert "loss_probiou_aux_0" in losses
    assert "loss_probiou_pre" in losses
    assert "loss_vfl_dn_0" in losses
    assert "loss_probiou_dn_0" in losses
    assert "loss_probiou_dn_pre" in losses
    assert "loss_bbox_dn_pre" in losses
    assert all(torch.isfinite(value).all() for value in losses.values())


def test_obb_criterion_accepts_dfine_extra_outputs():
    matcher = OBBHungarianMatcher(weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_probiou": 2})
    criterion = OBBDEIMCriterion(
        matcher=matcher,
        weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_probiou": 2},
        losses=["vfl", "boxes"],
        num_classes=2,
    )

    logits = torch.zeros(1, 2, 2)
    boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.25], [0.2, 0.2, 0.2, 0.1, 0.5]]])
    corners = torch.zeros(1, 2, 4 * 9)
    refs = boxes.clone()

    outputs = {
        "pred_logits": logits,
        "pred_boxes": boxes,
        "pred_corners": corners,
        "ref_points": refs,
        "up": torch.tensor([0.5]),
        "reg_scale": torch.tensor([4.0]),
        "aux_outputs": [
            {
                "pred_logits": logits.clone(),
                "pred_boxes": boxes.clone(),
                "pred_corners": corners.clone(),
                "ref_points": refs.clone(),
            }
        ],
        "pre_outputs": {"pred_logits": logits.clone(), "pred_boxes": boxes.clone()},
        "enc_aux_outputs": [{"pred_logits": logits.clone(), "pred_boxes": boxes.clone()}],
        "enc_meta": {"class_agnostic": False},
    }
    targets = [
        {
            "labels": torch.tensor([0]),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.25]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    losses = criterion(outputs, targets, epoch=0)

    assert "loss_vfl" in losses
    assert "loss_bbox" in losses
    assert "loss_probiou" in losses
    assert all(torch.isfinite(value).all() for value in losses.values())


def test_obb_criterion_computes_dfine_fgl_loss_for_local_outputs():
    reg_max = 8
    criterion = OBBDEIMCriterion(
        matcher=_FixedMatcher(),
        weight_dict={"loss_vfl": 1, "loss_bbox": 5, "loss_probiou": 2, "loss_fgl": 0.15},
        losses=["vfl", "boxes", "local"],
        num_classes=2,
        reg_max=reg_max,
    )

    logits = torch.zeros(1, 2, 2)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.1, 0.25], [0.3, 0.4, 0.2, 0.1, 0.50]]],
        dtype=torch.float32,
    )
    pred_corners = torch.zeros(1, 2, 4 * (reg_max + 1))
    outputs = {
        "pred_logits": logits,
        "pred_boxes": boxes,
        "pred_corners": pred_corners,
        "ref_points": boxes.clone(),
        "up": torch.tensor([0.5]),
        "reg_scale": torch.tensor([4.0]),
        "aux_outputs": [
            {
                "pred_logits": logits.clone(),
                "pred_boxes": boxes.clone(),
                "pred_corners": pred_corners.clone(),
                "ref_points": boxes.clone(),
                "up": torch.tensor([0.5]),
                "reg_scale": torch.tensor([4.0]),
            }
        ],
    }
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": boxes.squeeze(0).clone(),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    losses = criterion(outputs, targets, epoch=0)

    assert "loss_fgl" in losses
    assert "loss_fgl_aux_0" in losses
    assert torch.isfinite(losses["loss_fgl"])
    assert torch.isfinite(losses["loss_fgl_aux_0"])


def test_obb_criterion_computes_ddf_and_angle_ddf_for_local_aux_outputs():
    reg_max = 8
    criterion = OBBDEIMCriterion(
        matcher=_FixedMatcher(),
        weight_dict={
            "loss_vfl": 1,
            "loss_bbox": 5,
            "loss_probiou": 2,
            "loss_fgl": 0.15,
            "loss_ddf": 1.5,
            "loss_ddf_angle": 0.5,
        },
        losses=["vfl", "boxes", "local"],
        num_classes=2,
        reg_max=reg_max,
        vfl_iou_type="prob_iou",
    )

    logits = torch.zeros(1, 2, 2)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.1, 0.25], [0.3, 0.4, 0.2, 0.1, 0.50]]],
        dtype=torch.float32,
    )
    pred_corners = torch.zeros(1, 2, 4 * (reg_max + 1))
    teacher_corners = torch.ones_like(pred_corners) * 0.25
    teacher_logits = torch.ones_like(logits)
    teacher_boxes = boxes.clone()
    teacher_boxes[..., 4] = torch.tensor([[0.30, 0.55]])

    outputs = {
        "pred_logits": logits,
        "pred_boxes": boxes,
        "pred_corners": pred_corners,
        "ref_points": boxes.clone(),
        "up": torch.tensor([0.5]),
        "reg_scale": torch.tensor([4.0]),
        "aux_outputs": [
            {
                "pred_logits": logits.clone(),
                "pred_boxes": boxes.clone(),
                "pred_corners": pred_corners.clone(),
                "ref_points": boxes.clone(),
                "teacher_corners": teacher_corners,
                "teacher_logits": teacher_logits,
                "teacher_boxes": teacher_boxes,
            }
        ],
    }
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": boxes.squeeze(0).clone(),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    losses = criterion(outputs, targets, epoch=0)

    assert "loss_ddf_aux_0" in losses
    assert "loss_ddf_angle_aux_0" in losses
    assert torch.isfinite(losses["loss_ddf_aux_0"])
    assert torch.isfinite(losses["loss_ddf_angle_aux_0"])


def test_obb_criterion_angle_ddf_uses_periodic_distance():
    reg_max = 8
    criterion = OBBDEIMCriterion(
        matcher=_FixedMatcher(),
        weight_dict={"loss_ddf_angle": 1},
        losses=["local"],
        num_classes=2,
        reg_max=reg_max,
        angle_factor=math.pi,
    )

    logits = torch.zeros(1, 2, 2)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.1, 0.01], [0.3, 0.4, 0.2, 0.1, 0.40]]],
        dtype=torch.float32,
    )
    teacher_boxes = boxes.clone()
    teacher_boxes[..., 4] = torch.tensor([[0.99, 0.40]])

    losses = criterion.loss_local(
        {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "pred_corners": torch.zeros(1, 2, 4 * (reg_max + 1)),
            "ref_points": boxes.clone(),
            "up": torch.tensor([0.5]),
            "reg_scale": torch.tensor([4.0]),
            "teacher_logits": torch.ones_like(logits),
            "teacher_corners": torch.zeros(1, 2, 4 * (reg_max + 1)),
            "teacher_boxes": teacher_boxes,
        },
        [
            {
                "labels": torch.tensor([0, 1], dtype=torch.int64),
                "boxes": boxes.squeeze(0).clone(),
                "orig_size": torch.tensor([100.0, 100.0]),
            }
        ],
        [
            (
                torch.tensor([0, 1], dtype=torch.int64),
                torch.tensor([0, 1], dtype=torch.int64),
            )
        ],
        num_boxes=2,
    )

    assert "loss_ddf_angle" in losses
    assert torch.isfinite(losses["loss_ddf_angle"])
    assert losses["loss_ddf_angle"] < 0.02


def test_obb_criterion_emits_zero_ddf_when_teacher_corners_match():
    reg_max = 8
    criterion = OBBDEIMCriterion(
        matcher=_FixedMatcher(),
        weight_dict={"loss_ddf": 1},
        losses=["local"],
        num_classes=2,
        reg_max=reg_max,
    )

    logits = torch.zeros(1, 2, 2)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.1, 0.25], [0.3, 0.4, 0.2, 0.1, 0.50]]],
        dtype=torch.float32,
    )
    pred_corners = torch.zeros(1, 2, 4 * (reg_max + 1))
    outputs = {
        "pred_logits": logits,
        "pred_boxes": boxes,
        "pred_corners": pred_corners,
        "ref_points": boxes.clone(),
        "up": torch.tensor([0.5]),
        "reg_scale": torch.tensor([4.0]),
        "teacher_logits": torch.ones_like(logits),
        "teacher_corners": pred_corners.clone(),
    }
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": boxes.squeeze(0).clone(),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    losses = criterion.loss_local(
        outputs,
        targets,
        [
            (
                torch.tensor([0, 1], dtype=torch.int64),
                torch.tensor([0, 1], dtype=torch.int64),
            )
        ],
        num_boxes=2,
    )

    assert "loss_ddf" in losses
    torch.testing.assert_close(losses["loss_ddf"], torch.tensor(0.0))


def test_obb_criterion_local_ddf_includes_unmatched_only_queries():
    reg_max = 8
    criterion = OBBDEIMCriterion(
        matcher=_DummyMatcher(),
        weight_dict={"loss_ddf": 1, "loss_ddf_angle": 1},
        losses=["local"],
        num_classes=2,
        reg_max=reg_max,
    )

    logits = torch.zeros(1, 2, 2)
    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.1, 0.25], [0.3, 0.4, 0.2, 0.1, 0.50]]],
        dtype=torch.float32,
    )
    pred_corners = torch.zeros(1, 2, 4 * (reg_max + 1))
    teacher_boxes = boxes.clone()
    teacher_boxes[..., 4] += 0.05
    losses = criterion.loss_local(
        {
            "pred_logits": logits,
            "pred_boxes": boxes,
            "pred_corners": pred_corners,
            "ref_points": boxes.clone(),
            "up": torch.tensor([0.5]),
            "reg_scale": torch.tensor([4.0]),
            "teacher_logits": torch.ones_like(logits),
            "teacher_corners": torch.ones_like(pred_corners) * 0.25,
            "teacher_boxes": teacher_boxes,
        },
        [
            {
                "labels": torch.zeros(0, dtype=torch.int64),
                "boxes": torch.zeros(0, 5, dtype=torch.float32),
                "orig_size": torch.tensor([100.0, 100.0]),
            }
        ],
        [
            (
                torch.zeros(0, dtype=torch.int64),
                torch.zeros(0, dtype=torch.int64),
            )
        ],
        num_boxes=1,
    )

    assert "loss_fgl" in losses
    assert "loss_ddf" in losses
    assert "loss_ddf_angle" in losses
    assert torch.isfinite(losses["loss_fgl"])
    assert torch.isfinite(losses["loss_ddf"])
    assert torch.isfinite(losses["loss_ddf_angle"])


def test_obb_criterion_forward_resets_ddf_balance_state_each_call():
    criterion = OBBDEIMCriterion(
        matcher=_FixedMatcher(),
        weight_dict={"loss_vfl": 1},
        losses=["vfl"],
        num_classes=2,
    )
    criterion.num_pos = torch.tensor(3.0)
    criterion.num_neg = torch.tensor(5.0)

    boxes = torch.tensor(
        [[[0.5, 0.5, 0.2, 0.1, 0.25], [0.3, 0.4, 0.2, 0.1, 0.50]]],
        dtype=torch.float32,
    )
    outputs = {
        "pred_logits": torch.zeros(1, 2, 2),
        "pred_boxes": boxes,
    }
    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": boxes.squeeze(0).clone(),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    criterion(outputs, targets, epoch=0)

    assert criterion.num_pos is None
    assert criterion.num_neg is None


def test_obb_criterion_vfl_iou_type_supports_hbox_rbox_and_prob_iou():
    outputs = {
        "pred_logits": torch.tensor([[[4.0, -4.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]
    indices = [(torch.tensor([0], dtype=torch.int64), torch.tensor([0], dtype=torch.int64))]

    hbox = OBBDEIMCriterion(
        matcher=OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_chamfer": 1, "cost_gd": 1}),
        weight_dict={"loss_vfl": 1},
        losses=["vfl"],
        num_classes=2,
        angle_factor=math.pi,
        vfl_iou_type="hbox_iou",
    ).loss_labels_vfl(outputs, targets, indices, num_boxes=1)["loss_vfl"]
    prob = OBBDEIMCriterion(
        matcher=OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_chamfer": 1, "cost_gd": 1}),
        weight_dict={"loss_vfl": 1},
        losses=["vfl"],
        num_classes=2,
        angle_factor=math.pi,
        vfl_iou_type="prob_iou",
    ).loss_labels_vfl(outputs, targets, indices, num_boxes=1)["loss_vfl"]
    rbox = OBBDEIMCriterion(
        matcher=OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_chamfer": 1, "cost_gd": 1}),
        weight_dict={"loss_vfl": 1},
        losses=["vfl"],
        num_classes=2,
        angle_factor=math.pi,
        vfl_iou_type="rbox_iou",
    ).loss_labels_vfl(outputs, targets, indices, num_boxes=1)["loss_vfl"]

    assert torch.isfinite(hbox)
    assert torch.isfinite(prob)
    assert torch.isfinite(rbox)


def _obb_label_loss(criterion, outputs, targets, indices):
    return criterion.loss_labels_vfl(
        outputs,
        targets,
        indices,
        num_boxes=1.0,
        values=torch.tensor([0.75], dtype=torch.float32),
    )["loss_vfl"]


def test_obb_criterion_vfl_weight_warmup_blends_for_first_500_iters():
    outputs = {
        "pred_logits": torch.tensor([[[0.25, -0.5], [0.5, 0.75]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0], [0.2, 0.2, 0.2, 0.1, 0.2]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]
    indices = [(torch.tensor([0], dtype=torch.int64), torch.tensor([0], dtype=torch.int64))]

    no_weight_criterion = OBBDEIMCriterion(
        matcher=_DummyMatcher(),
        weight_dict={},
        losses=["vfl"],
        num_classes=2,
        no_weight_vfl_epoch=10,
        no_weight_vfl_warmup_iter=500,
    )
    no_weight_criterion.set_epoch(9)
    no_weight_loss = _obb_label_loss(no_weight_criterion, outputs, targets, indices)

    weighted_criterion = OBBDEIMCriterion(
        matcher=_DummyMatcher(),
        weight_dict={},
        losses=["vfl"],
        num_classes=2,
    )
    weighted_loss = _obb_label_loss(weighted_criterion, outputs, targets, indices)

    warmup_criterion = OBBDEIMCriterion(
        matcher=_DummyMatcher(),
        weight_dict={},
        losses=["vfl"],
        num_classes=2,
        no_weight_vfl_epoch=10,
        no_weight_vfl_warmup_iter=500,
    )
    warmup_criterion.set_epoch(10)
    warmup_criterion.step = 250
    warmup_criterion.epoch_step = 1000
    warmup_loss = _obb_label_loss(warmup_criterion, outputs, targets, indices)

    torch.testing.assert_close(warmup_loss, no_weight_loss * 0.5 + weighted_loss * 0.5)


def test_obb_criterion_bbox_angle_l1_uses_periodic_distance():
    criterion = OBBDEIMCriterion(
        matcher=OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_bbox": 1, "cost_probiou": 1}),
        weight_dict={"loss_bbox": 1},
        losses=["boxes"],
        num_classes=1,
        angle_factor=math.pi,
    )
    outputs = {
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.95]]]),
        "pred_logits": torch.zeros(1, 1, 1),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, -0.05]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]
    indices = [(torch.tensor([0], dtype=torch.int64), torch.tensor([0], dtype=torch.int64))]

    losses = criterion.loss_boxes(outputs, targets, indices, num_boxes=1)

    assert losses["loss_bbox"] < 1e-6


def test_obb_criterion_builds_per_match_loss_labels_with_geometry():
    criterion = OBBDEIMCriterion(
        matcher=OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_bbox": 1, "cost_probiou": 1}),
        weight_dict={"loss_vfl": 1, "loss_bbox": 1, "loss_probiou": 1},
        losses=["vfl", "boxes"],
        num_classes=2,
        angle_factor=math.pi,
    )
    outputs = {
        "pred_logits": torch.tensor([[[4.0, -4.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]
    indices = [(torch.tensor([0], dtype=torch.int64), torch.tensor([0], dtype=torch.int64))]

    labels = criterion._build_match_loss_labels(outputs, targets, indices)

    assert labels == [[{"cls": labels[0][0]["cls"], "box": 0.0, "prob": labels[0][0]["prob"]}]]
    assert labels[0][0]["cls"] >= 0
    assert labels[0][0]["prob"] >= 0


def test_obb_criterion_visualizes_match_losses(tmp_path, monkeypatch):
    import engine.obbdeim.criterion as criterion_mod

    monkeypatch.setattr(criterion_mod, "VIS_LOSS_MATCH", True)
    monkeypatch.setattr(criterion_mod, "VIS_LOSS_MATCH_DIR", str(tmp_path))
    monkeypatch.setattr(criterion_mod, "_vis_loss_match_call_idx", 0)

    criterion = OBBDEIMCriterion(
        matcher=OBBHungarianMatcher(weight_dict={"cost_class": 1, "cost_bbox": 1, "cost_probiou": 1}),
        weight_dict={"loss_vfl": 1},
        losses=["vfl"],
        num_classes=2,
        angle_factor=math.pi,
    )
    outputs = {
        "pred_logits": torch.tensor([[[4.0, -4.0]]]),
        "pred_boxes": torch.tensor([[[0.5, 0.5, 0.2, 0.1, 0.0]]]),
    }
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
            "orig_size": torch.tensor([100.0, 100.0]),
        }
    ]

    criterion(outputs, targets, epoch=0)

    assert (tmp_path / "call0000_img0.png").is_file()
