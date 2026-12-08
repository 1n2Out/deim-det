import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine  # noqa: F401
from engine.core import YAMLConfig


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/mutilmodality/deim_dfine_hgnetv2_n_mm_obb_runtime_only.yml",
        "configs/mutilmodality/deim_dfine_hgnetv2_s_mm_obb_runtime_only.yml",
        "configs/mutilmodality/deim_dfine_hgnetv2_m_mm_obb_runtime_only.yml",
        "configs/mutilmodality/deim_dfine_hgnetv2_l_mm_obb_runtime_only.yml",
        "configs/mutilmodality/deim_dfine_hgnetv2_x_mm_obb_runtime_only.yml",
        "configs/mutilmodality/dfine_hgnetv2_n_mm_obb_runtime_only.yml",
        "configs/mutilmodality/dfine_hgnetv2_s_mm_obb_runtime_only.yml",
        "configs/mutilmodality/dfine_hgnetv2_m_mm_obb_runtime_only.yml",
        "configs/mutilmodality/dfine_hgnetv2_l_mm_obb_runtime_only.yml",
        "configs/mutilmodality/dfine_hgnetv2_x_mm_obb_runtime_only.yml",
    ],
)
def test_dronevehicle_multimodal_obb_config_loads(config_path):
    cfg = YAMLConfig(config_path)

    assert cfg.yaml_cfg["model"] == "DEIM_MG"
    assert cfg.yaml_cfg["criterion"] == "OBBDEIMCriterion"
    assert cfg.yaml_cfg["postprocessor"] == "OBBPostProcessor"
    assert "dronevehicle" not in Path(config_path).name
    assert "dronevehicle" not in cfg.yaml_cfg["output_dir"]
