from pathlib import Path

import pytest
import torch

import engine.data  # noqa: F401
from engine.core import YAMLConfig


CONFIG_PATH = Path("configs/obb/obb_dotav15_debug.yml")
TRAIN_IMAGE_DIR = Path("/root/code/project/datasets/DOTAv1.5/images/train")
TRAIN_LABEL_DIR = Path("/root/code/project/datasets/DOTAv1.5/labels/train")
DATA_YAML = Path("/root/code/project/datasets/DOTAv1.5/data.yaml")
OV_OBB_CONFIG_PATH = Path("configs_easy/dfine-obb-ov.yml")
OV_OBB_MM_CONFIG_PATH = Path("configs_easy/dfine-obb-mm-ov.yml")
UAV_ROD_IMAGE_DIR = Path("/root/code/project/UAV-ROD/train/images")
UAV_ROD_LABEL_DIR = Path("/root/code/project/UAV-ROD/train/labels")
UAV_ROD_DATA_YAML = Path("/root/code/project/UAV-ROD/uav_rod_obb.yaml")
UAV_ROD_TEXT_CACHE = Path("text_embedding/tips_v2_uavrob_text_cache.pth")


@pytest.mark.skipif(
    not (CONFIG_PATH.exists() and TRAIN_IMAGE_DIR.exists() and TRAIN_LABEL_DIR.exists() and DATA_YAML.exists()),
    reason="DOTAv1.5 dataset path is unavailable",
)
def test_obb_debug_config_instantiates_train_dataloader():
    cfg = YAMLConfig(str(CONFIG_PATH))
    loader = cfg.train_dataloader

    assert loader.dataset.__class__.__name__ == "OBBDetection"
    samples, targets = next(iter(loader))

    assert samples.shape[1:] == (3, 640, 640)
    assert len(targets) > 0
    for target in targets:
        assert target["boxes"].shape[-1] == 5
        assert torch.isfinite(target["boxes"]).all()
        if target["boxes"].numel() > 0:
            assert torch.all(target["boxes"][:, :4] >= 0)
            assert torch.all(target["boxes"][:, :4] <= 1)


@pytest.mark.skipif(
    not (
        UAV_ROD_IMAGE_DIR.exists()
        and UAV_ROD_LABEL_DIR.exists()
        and UAV_ROD_DATA_YAML.exists()
        and UAV_ROD_TEXT_CACHE.exists()
    ),
    reason="UAV-ROD OBB OV dataset or text cache path is unavailable",
)
def test_dfine_obb_ov_config_builds_dataset_with_text_cache():
    cfg = YAMLConfig(str(OV_OBB_CONFIG_PATH))
    dataset = cfg.train_dataloader.dataset

    assert dataset.__class__.__name__ == "OBBDetection"
    assert dataset._text_cache_file == str(UAV_ROD_TEXT_CACHE)
    assert "car" in dataset.text_cache


def test_dfine_obb_mm_ov_easy_config_uses_multimodal_obb_components():
    cfg = YAMLConfig(str(OV_OBB_MM_CONFIG_PATH)).yaml_cfg

    train_dataset = cfg["train_dataloader"]["dataset"]
    val_dataset = cfg["val_dataloader"]["dataset"]

    assert cfg["num_classes"] == 5
    assert cfg["text_cache_file"] == "text_embedding/tips_v2_dronevehicle_text_cache.pth"
    assert train_dataset["type"] == "MultimodalOBBDetection"
    assert train_dataset["img_folder"] == "/root/code/project/dataset_dronevehicle_obb_mm/images/train"
    assert train_dataset["label_folder"] == "/root/code/project/dataset_dronevehicle_obb_mm/labels/train"
    assert train_dataset["modality_folder"] == "/root/code/project/dataset_dronevehicle_obb_mm/modality_images/train"
    assert train_dataset["modality_format"] == "image"
    assert train_dataset["modality_size_mismatch"] == "error"
    assert train_dataset["data_yaml"] == "/root/code/project/dataset_dronevehicle_obb_mm/data.yaml"
    assert train_dataset["transforms"]["type"] == "MultimodalOBBCompose"
    train_ops = train_dataset["transforms"]["ops"]
    assert "NormalizeNPYMinMax" in [op["type"] for op in train_ops]
    assert next(op for op in train_ops if op["type"] == "RandomLoadTexts")["num_classes"] == 5

    assert val_dataset["type"] == "MultimodalOBBDetection"
    assert val_dataset["img_folder"] == "/root/code/project/dataset_dronevehicle_obb_mm/images/val"
    assert val_dataset["label_folder"] == "/root/code/project/dataset_dronevehicle_obb_mm/labels/val"
    assert val_dataset["modality_folder"] == "/root/code/project/dataset_dronevehicle_obb_mm/modality_images/val"
    assert val_dataset["modality_format"] == "image"
    assert val_dataset["modality_size_mismatch"] == "error"
    assert val_dataset["data_yaml"] == "/root/code/project/dataset_dronevehicle_obb_mm/data.yaml"
    assert val_dataset["transforms"]["type"] == "MultimodalOBBCompose"
    assert "NormalizeNPYMinMax" in [op["type"] for op in val_dataset["transforms"]["ops"]]

    assert cfg["train_dataloader"]["collate_fn"]["type"] == "BatchMultimodalCollateFunction"
    assert cfg["val_dataloader"]["collate_fn"]["type"] == "BatchMultimodalCollateFunction"
    assert cfg["OVDEIM_MG"]["yaml_path"] == "configs/mutilmodality/yaml/dfine-s-mm-ov-obb.yaml"


def _train_transform_types(config_path):
    cfg = YAMLConfig(str(config_path)).yaml_cfg
    transforms = cfg["train_dataloader"]["dataset"]["transforms"]
    return cfg, [op["type"] for op in transforms["ops"]], transforms


def test_ov_deim_obb_keeps_mosaic_mixup_with_text_transforms():
    cfg, op_types, transforms = _train_transform_types("configs/ov/deim/ov_obb_deim_hgnetv2_n_uavrob.yml")
    collate_fn = cfg["train_dataloader"]["collate_fn"]

    assert op_types[:3] == ["OBBMosaic", "OBBRandomHorizontalFlip", "OBBRandomRotate"]
    assert op_types[-2:] == ["RandomLoadTexts", "LookupTextFeats"]
    assert transforms["policy"]["ops"] == ["OBBMosaic"]
    assert transforms["mosaic_prob"] == 0.5
    assert collate_fn["mixup_prob"] == 0.5
    assert collate_fn["mixup_epochs"] == [4, 78]


def test_ov_dfine_obb_clears_inherited_detection_aug_policy():
    cfg, op_types, transforms = _train_transform_types("configs/ov/dfine/ov_obb_dfine_hgnetv2_n_uavrob.yml")
    collate_fn = cfg["train_dataloader"]["collate_fn"]

    assert "OBBMosaic" not in op_types
    assert op_types[-2:] == ["RandomLoadTexts", "LookupTextFeats"]
    assert transforms["policy"] is None
    assert transforms["mosaic_prob"] is None
    assert collate_fn["mixup_prob"] == 0.0
    assert collate_fn["mixup_epochs"] is None


def test_ultralytics_deim_obb_mg_has_mosaic_stop_policy():
    cfg, op_types, transforms = _train_transform_types("configs/ultralytics-yaml/deim_dfine_hgnetv2_n_obb_mg.yml")
    collate_fn = cfg["train_dataloader"]["collate_fn"]

    assert op_types[0] == "OBBMosaic"
    assert transforms["policy"] == {
        "name": "stop_epoch",
        "epoch": [4, 78, 148],
        "ops": ["OBBMosaic"],
    }
    assert transforms["mosaic_prob"] == 0.5
    assert collate_fn["mixup_prob"] == 0.5
    assert collate_fn["mixup_epochs"] == [4, 78]
    assert collate_fn["stop_epoch"] == 148


@pytest.mark.skipif(
    not (
        UAV_ROD_IMAGE_DIR.exists()
        and UAV_ROD_LABEL_DIR.exists()
        and UAV_ROD_DATA_YAML.exists()
    ),
    reason="UAV-ROD OBB dataset path is unavailable",
)
def test_obb_config_passes_dataset_category_names_to_evaluator():
    cfg = YAMLConfig(str(OV_OBB_CONFIG_PATH))

    assert cfg.evaluator.category2name == cfg.val_dataloader.dataset.category2name
