import sys
from pathlib import Path
from types import MethodType

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.obbdeim.decoder import MSDeformableAttention, OBBDFINETransformer, OBBRTDETRTransformerv2


def test_obb_decoder_forward_returns_five_dim_boxes():
    decoder = OBBRTDETRTransformerv2(
        num_classes=2,
        hidden_dim=16,
        feat_channels=[16],
        feat_strides=[8],
        num_levels=1,
        num_queries=4,
        num_layers=2,
        dim_feedforward=32,
        nhead=4,
        num_points=[2],
        num_denoising=0,
    )
    decoder.eval()

    outputs = decoder([torch.rand(1, 16, 4, 4)])

    assert outputs["pred_boxes"].shape == (1, 4, 5)


def test_ms_deformable_attention_accepts_five_dim_rotated_reference_points():
    attn = MSDeformableAttention(
        embed_dim=8,
        num_heads=2,
        num_levels=1,
        num_points=[2],
    )

    query = torch.rand(1, 3, 8)
    value = torch.rand(1, 4, 8)
    reference_points = torch.tensor(
        [[[[0.5, 0.5, 0.4, 0.2, 0.25]], [[0.4, 0.6, 0.3, 0.3, 0.5]], [[0.6, 0.4, 0.2, 0.4, 0.75]]]],
        dtype=torch.float32,
    )

    output = attn(query, reference_points, value, [(2, 2)])

    assert output.shape == query.shape


def test_obb_decoder_passes_angle_scaled_five_dim_reference_to_attention():
    angle_factor = 3.0
    decoder = OBBRTDETRTransformerv2(
        num_classes=2,
        hidden_dim=16,
        feat_channels=[16],
        feat_strides=[8],
        num_levels=1,
        num_queries=4,
        num_layers=1,
        dim_feedforward=32,
        nhead=4,
        num_points=[2],
        num_denoising=0,
        angle_factor=angle_factor,
    )
    decoder.eval()

    captured = {}
    cross_attn = decoder.decoder.layers[0].cross_attn

    def capture_forward(self, query, reference_points, value, value_spatial_shapes, value_mask=None):
        captured["reference_points"] = reference_points.detach().clone()
        return torch.zeros_like(query)

    cross_attn.forward = MethodType(capture_forward, cross_attn)

    decoder([torch.rand(1, 16, 4, 4)])

    reference_points = captured["reference_points"]
    assert reference_points.shape[-1] == 5
    torch.testing.assert_close(
        reference_points[..., -1],
        torch.full_like(reference_points[..., -1], 0.5 * angle_factor),
    )


def test_obb_dfine_decoder_eval_forward_returns_five_dim_boxes():
    decoder = OBBDFINETransformer(
        num_classes=2,
        hidden_dim=16,
        feat_channels=[16],
        feat_strides=[8],
        num_levels=1,
        num_queries=4,
        num_layers=2,
        dim_feedforward=32,
        nhead=4,
        num_points=[2],
        num_denoising=0,
        reg_max=8,
        reg_scale=4,
    )
    decoder.eval()

    outputs = decoder([torch.rand(1, 16, 4, 4)])

    assert outputs["pred_logits"].shape == (1, 4, 2)
    assert outputs["pred_boxes"].shape == (1, 4, 5)
    assert torch.isfinite(outputs["pred_boxes"]).all()


def test_obb_dfine_decoder_train_forward_returns_dfine_aux_outputs():
    decoder = OBBDFINETransformer(
        num_classes=2,
        hidden_dim=16,
        feat_channels=[16],
        feat_strides=[8],
        num_levels=1,
        num_queries=4,
        num_layers=2,
        dim_feedforward=32,
        nhead=4,
        num_points=[2],
        num_denoising=0,
        reg_max=8,
        reg_scale=4,
    )
    decoder.train()

    targets = [
        {
            "labels": torch.tensor([0, 1], dtype=torch.int64),
            "boxes": torch.tensor(
                [
                    [0.50, 0.50, 0.25, 0.20, 0.25],
                    [0.30, 0.35, 0.20, 0.15, 0.50],
                ],
                dtype=torch.float32,
            ),
            "orig_size": torch.tensor([32, 32], dtype=torch.float32),
        }
    ]

    outputs = decoder([torch.rand(1, 16, 4, 4)], targets)

    assert outputs["pred_boxes"].shape[-1] == 5
    assert outputs["pred_corners"].shape[-1] == 4 * (decoder.reg_max + 1)
    assert outputs["ref_points"].shape[-1] == 5
    assert outputs["pre_outputs"]["pred_boxes"].shape[-1] == 5
    assert outputs["aux_outputs"][0]["pred_boxes"].shape[-1] == 5
    assert outputs["aux_outputs"][0]["teacher_boxes"].shape[-1] == 5
    assert outputs["enc_aux_outputs"][0]["pred_boxes"].shape[-1] == 5


def test_obb_dfine_decoder_dn_outputs_include_teacher_boxes():
    decoder = OBBDFINETransformer(
        num_classes=2,
        hidden_dim=16,
        feat_channels=[16],
        feat_strides=[8],
        num_levels=1,
        num_queries=4,
        num_layers=2,
        dim_feedforward=32,
        nhead=4,
        num_points=[2],
        num_denoising=2,
        reg_max=8,
        reg_scale=4,
    )
    decoder.train()
    targets = [
        {
            "labels": torch.tensor([0], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.25]], dtype=torch.float32),
            "orig_size": torch.tensor([32.0, 32.0]),
        }
    ]

    outputs = decoder([torch.rand(1, 16, 4, 4)], targets)

    assert outputs["dn_outputs"][0]["teacher_boxes"].shape[-1] == 5


def test_obb_dfine_decoder_passes_angle_scaled_reference_to_attention():
    angle_factor = 3.0
    decoder = OBBDFINETransformer(
        num_classes=2,
        hidden_dim=16,
        feat_channels=[16],
        feat_strides=[8],
        num_levels=1,
        num_queries=4,
        num_layers=1,
        dim_feedforward=32,
        nhead=4,
        num_points=[2],
        num_denoising=0,
        reg_max=8,
        reg_scale=4,
        angle_factor=angle_factor,
    )
    decoder.eval()

    captured = {}
    cross_attn = decoder.decoder.layers[0].cross_attn

    def capture_forward(self, query, reference_points, value, value_spatial_shapes):
        captured["reference_points"] = reference_points.detach().clone()
        return torch.zeros_like(query)

    cross_attn.forward = MethodType(capture_forward, cross_attn)
    decoder([torch.rand(1, 16, 4, 4)])

    reference_points = captured["reference_points"]
    assert reference_points.shape[-1] == 5
    torch.testing.assert_close(
        reference_points[..., -1],
        torch.full_like(reference_points[..., -1], 0.5 * angle_factor),
    )
