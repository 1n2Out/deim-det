import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.core import YAMLConfig, load_config


OV_CONFIG_PATHS = [
    "configs/ov/deim/ov_deim_hgnetv2_l_visdrone.yml",
    "configs/ov/deim/ov_deim_hgnetv2_m_visdrone.yml",
    "configs/ov/deim/ov_deim_hgnetv2_n_visdrone.yml",
    "configs/ov/deim/ov_deim_hgnetv2_s_visdrone.yml",
    "configs/ov/deim/ov_deim_hgnetv2_x_visdrone.yml",
    "configs/ov/dfine/ov_dfine_hgnetv2_l_visdrone.yml",
    "configs/ov/dfine/ov_dfine_hgnetv2_m_visdrone.yml",
    "configs/ov/dfine/ov_dfine_hgnetv2_n_visdrone.yml",
    "configs/ov/dfine/ov_dfine_hgnetv2_n_mal_visdrone.yml",
    "configs/ov/dfine/ov_dfine_hgnetv2_s_visdrone.yml",
    "configs/ov/dfine/ov_dfine_hgnetv2_x_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_dinov3_l_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_dinov3_m_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_dinov3_s_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_dinov3_x_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_hgnetv2_atto_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_hgnetv2_femto_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_hgnetv2_n_visdrone.yml",
    "configs/ov/deimv2/ov_deimv2_hgnetv2_pico_visdrone.yml",
]

MULTIMODALITY_OV_CONFIG_PATHS = [
    f"configs/mutilmodality/dfine_hgnetv2_{size}_mm_ov_runtime_only.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/mutilmodality/deim_dfine_hgnetv2_{size}_mm_ov_runtime_only.yml"
    for size in ("n", "s", "m", "l", "x")
]

MULTIMODALITY_OV_OBB_CONFIG_PATHS = [
    f"configs/mutilmodality/dfine_hgnetv2_{size}_mm_ov_obb_runtime_only.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/mutilmodality/deim_dfine_hgnetv2_{size}_mm_ov_obb_runtime_only.yml"
    for size in ("n", "s", "m", "l", "x")
]

ULTRALYTICS_OV_SEG_CONFIG_PATHS = [
    f"configs/ultralytics-yaml/dfine_hgnetv2_{size}_ov_seg_mg.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/ultralytics-yaml/deim_dfine_hgnetv2_{size}_ov_seg_mg.yml"
    for size in ("n", "s", "m", "l", "x")
]

ULTRALYTICS_OV_OBB_CONFIG_PATHS = [
    f"configs/ultralytics-yaml/dfine_hgnetv2_{size}_ov_obb_mg.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/ultralytics-yaml/deim_dfine_hgnetv2_{size}_ov_obb_mg.yml"
    for size in ("n", "s", "m", "l", "x")
]

MULTIMODALITY_OV_SEG_CONFIG_PATHS = [
    f"configs/mutilmodality/dfine_hgnetv2_{size}_mm_ov_seg_runtime_only.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/mutilmodality/deim_dfine_hgnetv2_{size}_mm_ov_seg_runtime_only.yml"
    for size in ("n", "s", "m", "l", "x")
]

STANDARD_OV_SEG_CONFIG_PATHS = [
    f"configs/ov/dfine/ov_dfine_hgnetv2_{size}_car_seg.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/ov/deim/ov_deim_hgnetv2_{size}_car_seg.yml"
    for size in ("n", "s", "m", "l", "x")
]

STANDARD_OV_OBB_CONFIG_PATHS = [
    f"configs/ov/dfine/ov_obb_dfine_hgnetv2_{size}_uavrob.yml"
    for size in ("n", "s", "m", "l", "x")
] + [
    f"configs/ov/deim/ov_obb_deim_hgnetv2_{size}_uavrob.yml"
    for size in ("n", "s", "m", "l", "x")
]


def test_ovdeim_visdrone_config_uses_standard_dataset_and_collate():
    cfg = load_config("configs/ov/deim/ov_deim_hgnetv2_s_visdrone.yml")

    assert cfg["model"] == "OVDEIM"
    assert cfg["criterion"] == "DEIMCriterion"
    assert cfg["train_dataloader"]["dataset"]["type"] == "CocoDetection"
    assert cfg["val_dataloader"]["dataset"]["type"] == "CocoDetection"
    assert cfg["train_dataloader"]["collate_fn"]["type"] == "BatchImageCollateFunction"
    assert cfg["val_dataloader"]["collate_fn"]["type"] == "BatchImageCollateFunction"


def test_ovdeim_visdrone_config_instantiates_model_without_pretrained_weights():
    cfg = YAMLConfig("configs/ov/deim/ov_deim_hgnetv2_s_visdrone.yml")
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    model = cfg.model
    criterion = cfg.criterion

    assert type(model).__name__ == "OVDEIM"
    assert type(criterion).__name__ == "DEIMCriterion"


def test_ovdfine_hgnetv2_visdrone_config_uses_hgnetv2_and_hybridencoder():
    cfg = load_config("configs/ov/dfine/ov_dfine_hgnetv2_s_visdrone.yml")

    assert cfg["OVDEIM"]["backbone"] == "HGNetv2"
    assert cfg["OVDEIM"]["encoder"] == "HybridEncoder"
    assert cfg["train_dataloader"]["dataset"]["type"] == "CocoDetection"
    assert cfg["train_dataloader"]["collate_fn"]["type"] == "BatchImageCollateFunction"
    assert cfg["val_dataloader"]["collate_fn"]["type"] == "BatchImageCollateFunction"


@pytest.mark.parametrize("config_path", OV_CONFIG_PATHS)
def test_new_ov_config_paths_load_with_standard_dataset_and_collate(config_path):
    cfg = load_config(config_path)

    assert cfg["model"] == "OVDEIM"
    assert cfg["criterion"] == "DEIMCriterion"
    assert cfg["train_dataloader"]["dataset"]["type"] == "CocoDetection"
    assert cfg["val_dataloader"]["dataset"]["type"] == "CocoDetection"
    assert cfg["train_dataloader"]["collate_fn"]["type"] == "BatchImageCollateFunction"
    assert cfg["val_dataloader"]["collate_fn"]["type"] == "BatchImageCollateFunction"


def test_new_ov_dfine_config_uses_hybridencoder():
    cfg = load_config("configs/ov/dfine/ov_dfine_hgnetv2_n_visdrone.yml")

    assert cfg["OVDEIM"]["encoder"] == "HybridEncoder"


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/ov/deim/_base_ov_deim.yml",
        "configs/ov/dfine/_base_ov_dfine.yml",
        "configs/ov/deimv2/_base_ov_deimv2.yml",
    ],
)
def test_ov_base_train_pipelines_include_random_text_loading(config_path):
    cfg = load_config(config_path)
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]

    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types
    assert op_types.index("RandomLoadTexts") > op_types.index("ConvertBoxes")
    assert op_types.index("LookupTextFeats") == op_types.index("RandomLoadTexts") + 1


@pytest.mark.parametrize("config_path", MULTIMODALITY_OV_CONFIG_PATHS)
def test_multimodality_ov_runtime_configs_use_text_features(config_path):
    cfg = load_config(config_path)

    size = Path(config_path).name.split("_hgnetv2_")[1].split("_")[0]
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]

    assert cfg["model"] == "OVDEIM_MG"
    assert cfg["num_classes"] == 6
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_m3fd_text_cache.pth"
    assert cfg["OVDEIM_MG"]["yaml_path"] == f"configs/mutilmodality/yaml/dfine-{size}-mm-ov.yaml"
    assert cfg["OVDEIM_MG"]["img_dim"] in {128, 256}
    assert cfg["OVDEIM_MG"]["text_dim"] == 768
    assert cfg["OVDEIM_MG"]["text_adapter_layers"] == 1
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types
    assert op_types.index("RandomLoadTexts") > op_types.index("ConvertBoxes")
    assert op_types.index("LookupTextFeats") == op_types.index("RandomLoadTexts") + 1


@pytest.mark.parametrize("config_path", ULTRALYTICS_OV_SEG_CONFIG_PATHS)
def test_ultralytics_ov_seg_runtime_configs_use_masks_and_text_features(config_path):
    cfg = load_config(config_path)

    size = Path(config_path).name.split("_hgnetv2_")[1].split("_")[0]
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]

    assert cfg["model"] == "OVDEIM_MG"
    assert cfg["postprocessor"] == "SegPostProcessor"
    assert "segm" in cfg["evaluator"]["iou_types"]
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_seg_text_cache.pth"
    assert cfg["OVDEIM_MG"]["yaml_path"] == f"configs/ultralytics-yaml/ov-seg-cfg/dfine-{size}-ov-seg.yaml"
    assert cfg["train_dataloader"]["dataset"]["return_masks"] is True
    assert cfg["val_dataloader"]["dataset"]["return_masks"] is True
    assert "mask_ps" in cfg["DEIMCriterion"]["losses"]
    assert "loss_mask_ps_ce" in cfg["DEIMCriterion"]["weight_dict"]
    assert "loss_mask_ps_dice" in cfg["DEIMCriterion"]["weight_dict"]
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types

    structure = load_config(cfg["OVDEIM_MG"]["yaml_path"])
    assert structure["decoder"][0][1] == "OVDFINESegTransformer"


@pytest.mark.parametrize("config_path", ULTRALYTICS_OV_OBB_CONFIG_PATHS)
def test_ultralytics_ov_obb_runtime_configs_use_obb_and_text_features(config_path):
    cfg = load_config(config_path)

    size = Path(config_path).name.split("_hgnetv2_")[1].split("_")[0]
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]

    assert cfg["model"] == "OVDEIM_MG"
    assert cfg["criterion"] == "OBBDEIMCriterion"
    assert cfg["postprocessor"] == "OBBPostProcessor"
    assert cfg["evaluator"]["type"] == "OBBEvaluator"
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_uavrob_text_cache.pth"
    assert cfg["OVDEIM_MG"]["yaml_path"] == f"configs/ultralytics-yaml/ov-obb-cfg/dfine-{size}-ov-obb.yaml"
    assert cfg["OVDEIM_MG"]["img_dim"] == (128 if size == "n" else 256)
    assert cfg["OVDEIM_MG"]["text_dim"] == 768
    assert cfg["OVDEIM_MG"]["text_adapter_layers"] == 1
    assert "OBBRandomRotate" in op_types
    assert "ConvertOBBBoxes" in op_types
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types
    assert op_types.index("RandomLoadTexts") > op_types.index("ConvertOBBBoxes")
    assert op_types.index("LookupTextFeats") == op_types.index("RandomLoadTexts") + 1

    structure = load_config(cfg["OVDEIM_MG"]["yaml_path"])
    assert structure["decoder"][0][1] == "OVOBBDFINETransformer"


@pytest.mark.parametrize("config_path", ULTRALYTICS_OV_OBB_CONFIG_PATHS)
def test_ultralytics_ov_obb_configs_instantiate_model_without_pretrained_weights(config_path):
    cfg = YAMLConfig(config_path)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    model = cfg.model
    criterion = cfg.criterion

    assert type(model).__name__ == "OVDEIM_MG"
    assert type(criterion).__name__ == "OBBDEIMCriterion"


@pytest.mark.parametrize("config_path", MULTIMODALITY_OV_OBB_CONFIG_PATHS)
def test_multimodality_ov_obb_runtime_configs_use_obb_and_text_cache(config_path):
    cfg = load_config(config_path)

    size = Path(config_path).name.split("_hgnetv2_")[1].split("_")[0]
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]

    assert cfg["model"] == "OVDEIM_MG"
    assert cfg["criterion"] == "OBBDEIMCriterion"
    assert cfg["postprocessor"] == "OBBPostProcessor"
    assert cfg["evaluator"]["type"] == "OBBEvaluator"
    assert cfg["num_classes"] == 5
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_dronevehicle_text_cache.pth"
    assert cfg["OVDEIM_MG"]["yaml_path"] == f"configs/mutilmodality/yaml/dfine-{size}-obb-mm-ov.yaml"
    assert cfg["OVDEIM_MG"]["img_dim"] == (128 if size == "n" else 256)
    assert cfg["OVDEIM_MG"]["text_dim"] == 768
    assert cfg["OVDEIM_MG"]["text_adapter_layers"] == 1
    assert "OBBRandomRotate" in op_types
    assert "ConvertOBBBoxes" in op_types
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types
    assert op_types.index("RandomLoadTexts") > op_types.index("ConvertOBBBoxes")
    assert op_types.index("LookupTextFeats") == op_types.index("RandomLoadTexts") + 1

    structure = load_config(cfg["OVDEIM_MG"]["yaml_path"])
    assert structure["decoder"][0][1] == "OVOBBDFINETransformer"


@pytest.mark.parametrize("config_path", MULTIMODALITY_OV_SEG_CONFIG_PATHS)
def test_multimodality_ov_seg_runtime_configs_use_masks_and_text_features(config_path):
    cfg = load_config(config_path)

    size = Path(config_path).name.split("_hgnetv2_")[1].split("_")[0]
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]

    assert cfg["model"] == "OVDEIM_MG"
    assert cfg["postprocessor"] == "SegPostProcessor"
    assert "segm" in cfg["evaluator"]["iou_types"]
    assert cfg["num_classes"] == 1
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_seg_text_cache.pth"
    assert cfg["OVDEIM_MG"]["yaml_path"] == f"configs/mutilmodality/yaml/dfine-{size}-seg-mm-ov.yaml"
    assert cfg["train_dataloader"]["dataset"]["return_masks"] is True
    assert cfg["val_dataloader"]["dataset"]["return_masks"] is True
    assert "mask_ps" in cfg["DEIMCriterion"]["losses"]
    assert "loss_mask_ps_ce" in cfg["DEIMCriterion"]["weight_dict"]
    assert "loss_mask_ps_dice" in cfg["DEIMCriterion"]["weight_dict"]
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types

    structure = load_config(cfg["OVDEIM_MG"]["yaml_path"])
    assert structure["decoder"][0][1] == "OVDFINESegTransformer"


@pytest.mark.parametrize("config_path", STANDARD_OV_SEG_CONFIG_PATHS)
def test_standard_ov_dfine_seg_configs_use_masks_and_text_features(config_path):
    cfg = load_config(config_path)
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]
    random_text = next(op for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"] if op["type"] == "RandomLoadTexts")

    assert cfg["model"] == "OVDEIM"
    assert cfg["postprocessor"] == "SegPostProcessor"
    assert "segm" in cfg["evaluator"]["iou_types"]
    assert cfg["OVDEIM"]["decoder"] == "OVDFINESegTransformer"
    assert cfg["train_dataloader"]["dataset"]["return_masks"] is True
    assert cfg["val_dataloader"]["dataset"]["return_masks"] is True
    assert "mask_ps" in cfg["DEIMCriterion"]["losses"]
    assert "loss_mask_ps_ce" in cfg["DEIMCriterion"]["weight_dict"]
    assert "loss_mask_ps_dice" in cfg["DEIMCriterion"]["weight_dict"]
    assert random_text["num_classes"] == cfg["num_classes"]
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types
    assert op_types.index("RandomLoadTexts") > op_types.index("ConvertBoxes")
    assert op_types.index("LookupTextFeats") == op_types.index("RandomLoadTexts") + 1


@pytest.mark.parametrize("config_path", STANDARD_OV_OBB_CONFIG_PATHS)
def test_standard_ov_obb_configs_use_text_features(config_path):
    cfg = load_config(config_path)
    op_types = [op["type"] for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"]]
    random_text = next(op for op in cfg["train_dataloader"]["dataset"]["transforms"]["ops"] if op["type"] == "RandomLoadTexts")

    assert cfg["model"] == "OVDEIM"
    assert cfg["criterion"] == "OBBDEIMCriterion"
    assert cfg["postprocessor"] == "OBBPostProcessor"
    assert cfg["evaluator"]["type"] == "OBBEvaluator"
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_uavrob_text_cache.pth"
    assert cfg["OVDEIM"]["decoder"] == "OVOBBDFINETransformer"
    assert random_text["num_classes"] == cfg["num_classes"]
    assert "OBBRandomRotate" in op_types
    assert "ConvertOBBBoxes" in op_types
    assert "RandomLoadTexts" in op_types
    assert "LookupTextFeats" in op_types
    assert op_types.index("RandomLoadTexts") > op_types.index("ConvertOBBBoxes")
    assert op_types.index("LookupTextFeats") == op_types.index("RandomLoadTexts") + 1


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/ov/deim/ov_deim_hgnetv2_n_visdrone.yml",
        "configs/ov/dfine/ov_dfine_hgnetv2_n_visdrone.yml",
        "configs/ov/deimv2/ov_deimv2_dinov3_s_visdrone.yml",
    ],
)
def test_new_ov_configs_instantiate_model_without_pretrained_weights(config_path):
    cfg = YAMLConfig(config_path)
    if "DINOv3STAs" in cfg.yaml_cfg:
        cfg.yaml_cfg["DINOv3STAs"]["weights_path"] = None
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    model = cfg.model
    criterion = cfg.criterion

    assert type(model).__name__ == "OVDEIM"
    assert type(criterion).__name__ == "DEIMCriterion"


@pytest.mark.parametrize("config_path", STANDARD_OV_SEG_CONFIG_PATHS)
def test_standard_ov_seg_configs_instantiate_model_without_pretrained_weights(config_path):
    cfg = YAMLConfig(config_path)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False

    model = cfg.model
    criterion = cfg.criterion

    assert type(model).__name__ == "OVDEIM"
    assert type(criterion).__name__ == "DEIMCriterion"
