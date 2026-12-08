import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.deim.o2m_c import (
    O2MCHead,
    O2MCLoss,
    O2MCOBBHead,
    O2MCOBBLoss,
    RotatedTaskAlignedAssigner,
    TaskAlignedAssigner,
)
from engine.deim.deim import DEIM
from engine.extre_module.tasks import DEIM_MG


def test_o2m_c_head_and_loss_backpropagate_for_multiscale_features():
    head = O2MCHead(feat_channels=[8, 16], feat_strides=[8, 16], num_classes=3)
    outputs = head([torch.randn(1, 8, 4, 4), torch.randn(1, 16, 2, 2)])
    loss = O2MCLoss(num_classes=3)(
        outputs,
        [
            {
                "labels": torch.tensor([1]),
                "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.4]]),
            }
        ],
    )

    assert outputs["pred_logits"].shape == (1, 20, 3)
    assert outputs["pred_distri"].shape == (1, 20, 68)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for module in head.cls_heads for parameter in module.parameters())
    assert any(parameter.grad is not None for module in head.reg_heads for parameter in module.parameters())


def test_o2m_c_head_supports_three_scales():
    head = O2MCHead(feat_channels=[4, 8, 16], feat_strides=[8, 16, 32], num_classes=2)
    outputs = head([
        torch.randn(2, 4, 8, 8),
        torch.randn(2, 8, 4, 4),
        torch.randn(2, 16, 2, 2),
    ])

    assert outputs["pred_logits"].shape == (2, 84, 2)
    assert outputs["pred_distri"].shape == (2, 84, 68)
    assert outputs["feature_shapes"] == [(8, 8), (4, 4), (2, 2)]


def test_task_aligned_assigner_selects_positive_anchor():
    assigner = TaskAlignedAssigner(topk=2)
    _, _, target_scores, foreground, _ = assigner(
        pred_scores=torch.tensor([[[0.9, 0.1], [0.8, 0.2], [0.1, 0.9]]]),
        pred_boxes=torch.tensor([[[0.0, 0.0, 16.0, 16.0], [0.0, 0.0, 12.0, 12.0], [16.0, 16.0, 32.0, 32.0]]]),
        anchor_points=torch.tensor([[8.0, 8.0], [6.0, 6.0], [24.0, 24.0]]),
        gt_labels=torch.tensor([[0]]),
        gt_boxes=torch.tensor([[[0.0, 0.0, 16.0, 16.0]]]),
    )

    assert foreground.any()
    assert target_scores[0, foreground[0], 0].gt(0).all()


def test_o2m_c_loss_is_finite_for_empty_targets():
    outputs = O2MCHead(feat_channels=[8], feat_strides=[8], num_classes=3)([torch.randn(1, 8, 4, 4)])
    loss = O2MCLoss(num_classes=3)(
        outputs,
        [{"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}],
    )

    assert torch.isfinite(loss)


def test_rotated_task_aligned_assigner_only_selects_anchors_inside_gt():
    assigner = RotatedTaskAlignedAssigner(topk=2, feat_strides=[8, 16])
    _, _, target_scores, foreground, _ = assigner(
        pred_scores=torch.tensor([[[0.9], [0.8]]]),
        pred_boxes=torch.tensor([[[16.0, 16.0, 12.0, 6.0, 0.0], [40.0, 40.0, 12.0, 6.0, 0.0]]]),
        anchor_points=torch.tensor([[16.0, 16.0], [40.0, 40.0]]),
        gt_labels=torch.tensor([[0]]),
        gt_boxes=torch.tensor([[[16.0, 16.0, 12.0, 6.0, 0.0]]]),
    )

    assert foreground.tolist() == [[True, False]]
    assert target_scores[0, 0, 0] > 0


def test_o2m_c_obb_head_and_loss_are_finite_and_backpropagate():
    head = O2MCOBBHead(feat_channels=[8, 16], feat_strides=[8, 16], num_classes=2)
    outputs = head([torch.randn(1, 8, 4, 4), torch.randn(1, 16, 2, 2)])
    loss = O2MCOBBLoss(num_classes=2)(
        outputs,
        [{"labels": torch.tensor([1]), "boxes": torch.tensor([[0.5, 0.5, 0.4, 0.2, 0.1]])}],
    )

    assert outputs["pred_angle"].shape == (1, 20, 1)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(parameter.grad is not None for module in head.reg_heads for parameter in module.parameters())
    assert any(parameter.grad is not None for module in head.angle_heads for parameter in module.parameters())


def test_o2m_c_obb_loss_is_finite_for_empty_targets():
    outputs = O2MCOBBHead(feat_channels=[8], feat_strides=[8], num_classes=2)(
        [torch.randn(1, 8, 4, 4)]
    )
    loss = O2MCOBBLoss(num_classes=2)(
        outputs,
        [{"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 5)}],
    )

    assert torch.isfinite(loss)


class _Layer(nn.Identity):
    f = -1
    i = 0


class _Decoder(nn.Module):
    f = [0]

    def forward(self, features, targets=None):
        return {
            "pred_logits": features[0].mean((2, 3)).unsqueeze(1),
            "pred_masks": torch.zeros(features[0].shape[0], 1, 8, 8),
            "num_queries_list": [1] * features[0].shape[0],
        }


class _AuxHead(nn.Module):
    def forward(self, features):
        return {"feature_mean": features[0].mean()}


class _DEIMEncoder(nn.Module):
    out_channels = [3]
    out_strides = [8]

    def forward(self, features):
        return [features]


def test_deim_runs_o2m_c_only_during_training():
    model = DEIM(
        backbone=nn.Identity(),
        encoder=_DEIMEncoder(),
        decoder=_Decoder(),
        o2m_c=True,
        num_classes=2,
    )

    assert "o2m_c" in model.train()(torch.randn(1, 3, 8, 8))
    assert "o2m_c" not in model.eval()(torch.randn(1, 3, 8, 8))
    model.deploy()
    assert model.o2m_c is None
    assert not any(name.startswith("o2m_c.") for name in model.state_dict())


def test_deim_mg_runs_o2m_c_only_during_training():
    model = DEIM_MG.__new__(DEIM_MG)
    nn.Module.__init__(model)
    model.backbone = nn.Sequential(_Layer())
    model.encoder = nn.Sequential()
    model.decoder = _Decoder()
    model.o2m_c = _AuxHead()
    model.save = [0]
    images = torch.randn(1, 3, 8, 8)

    assert "o2m_c" in model.train()(images)
    eval_outputs = model.eval()(images)
    assert "o2m_c" not in eval_outputs
    assert set(eval_outputs) == {"pred_logits", "pred_masks", "num_queries_list"}


def test_dfine_s_obb_o2m_c_config_builds_expected_head_and_smoke_settings():
    config_path = ROOT / "configs/ultralytics-yaml/cfg-improve/decoder/rtdetrv3/dfine-s-obb-rtdetrv3.yaml"
    model = DEIM_MG(str(config_path), num_classes=1, eval_spatial_size=(64, 64))

    assert isinstance(model.o2m_obb_c, O2MCOBBHead)
    assert model.o2m_obb_c.feat_strides == (8, 16, 32)
    assert model.decoder.mgsa_groups == 3
    assert model.decoder.o2m_t is True
