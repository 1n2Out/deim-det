import importlib
import sys
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_export_flat_config_removes_include_and_preserves_merged_values(tmp_path):
    module = importlib.import_module("tools.utils.export_flat_yml")

    base = tmp_path / "base.yml"
    child = tmp_path / "child.yml"
    out = tmp_path / "flat.yml"

    base.write_text(
        yaml.safe_dump(
            {
                "model": "BaseModel",
                "optimizer": {"type": "SGD", "lr": 0.1},
                "train_dataloader": {"dataset": {"img_folder": "base/images"}},
            },
            sort_keys=False,
        )
    )
    child.write_text(
        yaml.safe_dump(
            {
                "__include__": ["base.yml"],
                "model": "ChildModel",
                "optimizer": {"lr": 0.01},
                "train_dataloader": {"dataset": {"ann_file": "child.json"}},
            },
            sort_keys=False,
        )
    )

    flat_cfg = module.export_flat_config(child, out)
    written = yaml.safe_load(out.read_text())

    assert "__include__" not in flat_cfg
    assert "__include__" not in written
    assert written == {
        "model": "ChildModel",
        "optimizer": {"type": "SGD", "lr": 0.01},
        "train_dataloader": {
            "dataset": {
                "img_folder": "base/images",
                "ann_file": "child.json",
            },
        },
    }


def test_export_flat_config_writes_dataloader_transform_modules_inline(tmp_path):
    module = importlib.import_module("tools.utils.export_flat_yml")

    config = tmp_path / "config.yml"
    out = tmp_path / "flat.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "train_dataloader": {
                    "dataset": {
                        "transforms": {
                            "ops": [
                                {"type": "RandomPhotometricDistort", "p": 0.5},
                                {"type": "Resize", "size": [640, 640]},
                            ],
                        },
                    },
                },
                "val_dataloader": {
                    "dataset": {
                        "transforms": {
                            "ops": [
                                {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
                            ],
                        },
                    },
                },
            },
            sort_keys=False,
        )
    )

    module.export_flat_config(config, out)

    text = out.read_text()
    assert "- {type: RandomPhotometricDistort, p: 0.5}" in text
    assert "- {type: Resize, size: [640, 640]}" in text
    assert "- {type: ConvertPILImage, dtype: float32, scale: true}" in text


def test_export_flat_config_writes_scalar_lists_inline(tmp_path):
    module = importlib.import_module("tools.utils.export_flat_yml")

    config = tmp_path / "config.yml"
    out = tmp_path / "flat.yml"
    config.write_text(
        yaml.safe_dump(
            {
                "HybridEncoder": {
                    "feat_strides": [8, 16, 32],
                    "use_encoder_idx": [2],
                },
                "DEIMCriterion": {
                    "losses": ["vfl", "boxes", "local"],
                },
                "optimizer": {
                    "params": [
                        {"params": "backbone", "lr": 0.0001},
                        {"params": "head", "lr": 0.001},
                    ],
                },
            },
            sort_keys=False,
        )
    )

    module.export_flat_config(config, out)

    text = out.read_text()
    assert "feat_strides: [8, 16, 32]" in text
    assert "use_encoder_idx: [2]" in text
    assert "losses: [vfl, boxes, local]" in text
    assert "params:\n  - params: backbone" in text
