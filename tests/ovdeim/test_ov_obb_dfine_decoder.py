import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.core import YAMLConfig
from engine.ovdeim.ovdfine_decoder_obb import OVOBBDFINETransformer


CONFIGS = [
    "configs/ov/dfine/ov_obb_dfine_hgnetv2_n_uavrob.yml",
    "configs/ov/dfine/ov_obb_dfine_hgnetv2_s_uavrob.yml",
    "configs/ov/dfine/ov_obb_dfine_hgnetv2_m_uavrob.yml",
    "configs/ov/dfine/ov_obb_dfine_hgnetv2_l_uavrob.yml",
    "configs/ov/dfine/ov_obb_dfine_hgnetv2_x_uavrob.yml",
    "configs/ov/deim/ov_obb_deim_hgnetv2_n_uavrob.yml",
    "configs/ov/deim/ov_obb_deim_hgnetv2_s_uavrob.yml",
    "configs/ov/deim/ov_obb_deim_hgnetv2_m_uavrob.yml",
    "configs/ov/deim/ov_obb_deim_hgnetv2_l_uavrob.yml",
    "configs/ov/deim/ov_obb_deim_hgnetv2_x_uavrob.yml",
]


def test_ov_obb_configs_build():
    for path in CONFIGS:
        cfg = YAMLConfig(path)
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

        model = cfg.model

        assert cfg.yaml_cfg["criterion"] == "OBBDEIMCriterion"
        assert cfg.yaml_cfg["postprocessor"] == "OBBPostProcessor"
        assert cfg.yaml_cfg["evaluator"]["type"] == "OBBEvaluator"
        assert type(model).__name__ == "OVDEIM"
        assert type(model.decoder).__name__ == "OVOBBDFINETransformer"
        assert tuple(model.text_feats.shape) == (1, 768)


def test_ov_obb_dfine_transformer_training_output_contract():
    transformer = OVOBBDFINETransformer(
        num_classes=1,
        hidden_dim=16,
        num_queries=5,
        feat_channels=[16],
        feat_strides=[32],
        num_levels=1,
        num_points=[2],
        nhead=4,
        num_layers=2,
        dim_feedforward=32,
        num_denoising=0,
        reg_max=4,
        reg_scale=2,
    )
    transformer.train()

    outputs = transformer(
        [torch.randn(2, 16, 4, 4)],
        targets=None,
        text_feats=torch.randn(1, 1, 16),
    )

    assert outputs["pred_logits"].shape == (2, 5, 1)
    assert outputs["pred_boxes"].shape == (2, 5, 5)
    assert outputs["pred_corners"].shape[:2] == (2, 5)
    assert outputs["ref_points"].shape == (2, 5, 5)
    assert "up" in outputs
    assert "reg_scale" in outputs
    assert "aux_outputs" in outputs
    assert "enc_aux_outputs" in outputs
    assert "pre_outputs" in outputs
    assert "enc_outputs_logits" in outputs
