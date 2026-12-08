import sys
import importlib
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.deim.postprocessor import SegPostProcessor
from engine.ovdeim.ovdeimev2_decoder import OVDEIMV2Transformer
from engine.ovdeim.ovdfine_decoder import OVDFINETransformer
from engine.ovdeim.ovdfine_decoder_seg import OVDFINESegTransformer


def test_ovdeim_transformer_module_is_removed():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("engine.ovdeim.ovdeim_decoder")


def test_ovdfine_transformer_forward_shapes_and_dfine_outputs():
    decoder = OVDFINETransformer(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32, 32],
        feat_strides=[8, 16],
        num_levels=2,
        num_points=[2, 2],
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
        aux_loss=True,
        reg_max=8,
    )
    decoder.train()

    feats = [
        torch.randn(2, 32, 8, 8),
        torch.randn(2, 32, 4, 4),
    ]
    text_feats = torch.randn(2, 3, 32)

    outputs = decoder(feats, text_feats=text_feats)

    assert isinstance(outputs, dict)
    assert outputs["pred_logits"].shape == (2, 5, 3)
    assert outputs["pred_boxes"].shape == (2, 5, 4)
    assert outputs["pred_corners"].shape == (2, 5, 36)
    assert outputs["ref_points"].shape == (2, 5, 4)
    assert "pre_outputs" in outputs
    assert outputs["pre_outputs"]["pred_logits"].shape == (2, 5, 3)
    assert outputs["pre_outputs"]["pred_boxes"].shape == (2, 5, 4)
    assert "aux_outputs" in outputs
    assert len(outputs["aux_outputs"]) == 1
    assert outputs["aux_outputs"][0]["pred_logits"].shape == (2, 5, 3)
    assert outputs["aux_outputs"][0]["pred_boxes"].shape == (2, 5, 4)
    assert outputs["aux_outputs"][0]["pred_corners"].shape == (2, 5, 36)
    assert outputs["enc_meta"] == {"class_agnostic": False}


def test_ovdfine_transformer_rejects_agnostic_query_selection():
    with pytest.raises(AssertionError, match="agnostic"):
        OVDFINETransformer(query_select_method="agnostic")


def test_ovdfine_transformer_eval_after_deploy_keeps_forward_working():
    decoder = OVDFINETransformer(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32, 32],
        feat_strides=[8, 16],
        num_levels=2,
        num_points=[2, 2],
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
        aux_loss=True,
        reg_max=8,
    )
    decoder.eval()

    for module in decoder.modules():
        if hasattr(module, "convert_to_deploy"):
            module.convert_to_deploy()

    feats = [
        torch.randn(1, 32, 8, 8),
        torch.randn(1, 32, 4, 4),
    ]
    text_feats = torch.randn(1, 3, 32)

    outputs = decoder(feats, text_feats=text_feats)

    assert outputs["pred_logits"].shape == (1, 5, 3)
    assert outputs["pred_boxes"].shape == (1, 5, 4)


def test_ovdfine_seg_transformer_forward_shapes_and_mask_outputs():
    decoder = OVDFINESegTransformer(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32, 32],
        feat_strides=[8, 16],
        num_levels=2,
        num_points=[2, 2],
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
        aux_loss=True,
        reg_max=8,
        seg_stride=4,
    )
    decoder.train()

    feats = [
        torch.randn(2, 32, 8, 8),
        torch.randn(2, 32, 4, 4),
    ]
    text_feats = torch.randn(2, 3, 32)

    outputs = decoder(feats, text_feats=text_feats)

    assert isinstance(outputs, dict)
    assert outputs["pred_logits"].shape == (2, 5, 3)
    assert outputs["pred_boxes"].shape == (2, 5, 4)
    assert outputs["pred_masks"].shape[:2] == (2, 5)
    assert outputs["pred_corners"].shape == (2, 5, 36)
    assert outputs["ref_points"].shape == (2, 5, 4)
    assert "aux_outputs" in outputs
    assert len(outputs["aux_outputs"]) == 1
    assert outputs["aux_outputs"][0]["pred_masks"].shape[:2] == (2, 5)
    assert outputs["enc_aux_outputs"][0]["pred_masks"].shape[:2] == (2, 5)
    assert outputs["enc_meta"] == {"class_agnostic": False}


def test_ovdfine_seg_transformer_rejects_agnostic_query_selection():
    with pytest.raises(AssertionError, match="agnostic"):
        OVDFINESegTransformer(query_select_method="agnostic")


def test_ovdfine_seg_transformer_eval_after_deploy_keeps_masks_and_postprocesses():
    decoder = OVDFINESegTransformer(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32, 32],
        feat_strides=[8, 16],
        num_levels=2,
        num_points=[2, 2],
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
        aux_loss=True,
        reg_max=8,
        seg_stride=4,
    )
    decoder.eval()

    for module in decoder.modules():
        if hasattr(module, "convert_to_deploy"):
            module.convert_to_deploy()

    feats = [
        torch.randn(1, 32, 8, 8),
        torch.randn(1, 32, 4, 4),
    ]
    text_feats = torch.randn(1, 3, 32)

    outputs = decoder(feats, text_feats=text_feats)

    assert outputs["pred_logits"].shape == (1, 5, 3)
    assert outputs["pred_boxes"].shape == (1, 5, 4)
    assert outputs["pred_masks"].shape[:2] == (1, 5)

    postprocessor = SegPostProcessor(num_classes=3, use_focal_loss=True, num_top_queries=5)
    results = postprocessor(outputs, torch.tensor([[64, 64]]))

    assert len(results) == 1
    assert {"labels", "boxes", "scores", "masks"} <= results[0].keys()
    assert results[0]["masks"].ndim == 3


def test_ovdeimv2_transformer_forward_shapes_and_deimv2_outputs():
    decoder = OVDEIMV2Transformer(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32, 32],
        feat_strides=[8, 16],
        num_levels=2,
        num_points=[2, 2],
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
        aux_loss=True,
        reg_max=8,
    )
    decoder.train()

    feats = [
        torch.randn(2, 32, 8, 8),
        torch.randn(2, 32, 4, 4),
    ]
    text_feats = torch.randn(2, 3, 32)

    outputs = decoder(feats, text_feats=text_feats)

    assert isinstance(outputs, dict)
    assert outputs["pred_logits"].shape == (2, 5, 3)
    assert outputs["pred_boxes"].shape == (2, 5, 4)
    assert outputs["pred_corners"].shape == (2, 5, 36)
    assert outputs["ref_points"].shape == (2, 5, 4)
    assert "pre_outputs" in outputs
    assert outputs["pre_outputs"]["pred_logits"].shape == (2, 5, 3)
    assert outputs["pre_outputs"]["pred_boxes"].shape == (2, 5, 4)
    assert "aux_outputs" in outputs
    assert len(outputs["aux_outputs"]) == 1
    assert outputs["aux_outputs"][0]["pred_logits"].shape == (2, 5, 3)
    assert outputs["aux_outputs"][0]["pred_boxes"].shape == (2, 5, 4)
    assert outputs["aux_outputs"][0]["pred_corners"].shape == (2, 5, 36)
    assert outputs["enc_meta"] == {"class_agnostic": False}
