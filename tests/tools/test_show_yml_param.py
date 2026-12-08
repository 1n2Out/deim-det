import importlib
import importlib.util
import subprocess
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SHOW_YML_PARAM = ROOT / "tools" / "utils" / "show_yml_param.py"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_show_yml_param_module(monkeypatch):
    fake_engine_core = types.ModuleType("engine.core")
    fake_engine_core.YAMLConfig = object

    monkeypatch.setitem(sys.modules, "engine.core", fake_engine_core)
    sys.modules.pop("show_yml_param", None)
    spec = importlib.util.spec_from_file_location("show_yml_param", SHOW_YML_PARAM)
    module = importlib.util.module_from_spec(spec)
    sys.modules["show_yml_param"] = module
    spec.loader.exec_module(module)
    return module


def test_build_summary_groups_core_config(monkeypatch):
    module = _load_show_yml_param_module(monkeypatch)
    cfg = {
        "task": "detection",
        "num_classes": 3,
        "epoches": 120,
        "output_dir": "./outputs/demo",
        "eval_spatial_size": [640, 640],
        "model": "DEIM",
        "criterion": "DEIMCriterion",
        "postprocessor": "PostProcessor",
        "DEIM": {
            "backbone": "HGNetv2",
            "encoder": "HybridEncoder",
            "decoder": "DFINETransformer",
        },
        "HGNetv2": {
            "name": "B4",
            "pretrained": False,
            "return_idx": [1, 2, 3],
            "freeze_at": 0,
            "local_model_dir": "./weight/hgnetv2/",
        },
        "HybridEncoder": {
            "in_channels": [512, 1024, 2048],
            "feat_strides": [8, 16, 32],
            "hidden_dim": 256,
            "nhead": 8,
            "num_encoder_layers": 1,
        },
        "DFINETransformer": {
            "feat_strides": [8, 16, 32],
            "hidden_dim": 256,
            "num_layers": 6,
            "num_queries": 300,
            "eval_idx": -1,
        },
        "DEIMCriterion": {
            "losses": ["vfl", "boxes"],
            "alpha": 0.75,
            "gamma": 2.0,
            "reg_max": 32,
            "weight_dict": {"loss_vfl": 1.0},
            "matcher": {"type": "HungarianMatcher"},
        },
        "PostProcessor": {
            "num_top_queries": 300,
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 0.001,
            "betas": [0.9, 0.999],
            "params": [{"params": "backbone", "lr": 0.0001}],
            "weight_decay": 0.0001,
        },
        "lr_scheduler": {
            "type": "MultiStepLR",
            "milestones": [100],
            "gamma": 0.1,
        },
        "lr_warmup_scheduler": {
            "type": "LinearWarmup",
            "warmup_duration": 500,
        },
        "clip_max_norm": 0.1,
        "lrsheduler": "flatcosine",
        "lr_gamma": 1.0,
        "warmup_iter": 500,
        "flat_epoch": 4000,
        "no_aug_epoch": 5,
        "use_amp": True,
        "use_ema": True,
        "sync_bn": True,
        "find_unused_parameters": False,
        "print_freq": 10,
        "checkpoint_freq": 2,
        "plot_train_batch_freq": 3,
        "verbose_type": "origin",
        "cache_imgsz": 960,
        "ram_cache": True,
        "yolo_metrice": True,
        "remap_mscoco_category": False,
        "use_focal_loss": True,
        "resume": None,
        "scaler": {
            "type": "GradScaler",
            "enabled": True,
        },
        "ema": {
            "type": "ModelEMA",
            "decay": 0.9999,
            "warmups": 1000,
            "start": 0,
        },
        "evaluator": {
            "type": "CocoEvaluator",
            "iou_types": ["bbox"],
        },
        "__include__": ["../base/optimizer.yml"],
        "train_dataloader": {
            "type": "DataLoader",
            "total_batch_size": 8,
            "num_workers": 4,
            "shuffle": True,
            "drop_last": True,
            "pin_memory": True,
            "dataset": {
                "type": "CocoDetection",
                "img_folder": "dataset/train/images",
                "ann_file": "dataset/train/annotations/data.json",
                "return_masks": False,
                "transforms": {
                    "type": "Compose",
                    "ops": [
                        {"type": "RandomHorizontalFlip"},
                        {"type": "Resize", "size": [640, 640]},
                    ],
                    "policy": {"name": "stop_epoch", "epoch": 10},
                },
            },
            "collate_fn": {
                "type": "BatchImageCollateFunction",
                "base_size": 640,
            },
        },
        "val_dataloader": {
            "type": "DataLoader",
            "total_batch_size": 4,
            "num_workers": 2,
            "shuffle": False,
            "drop_last": False,
            "pin_memory": True,
            "dataset": {
                "type": "CocoDetection",
                "img_folder": "dataset/val/images",
                "ann_file": "dataset/val/annotations/data.json",
                "return_masks": False,
                "transforms": {
                    "type": "Compose",
                    "ops": [
                        {"type": "Resize", "size": [640, 640]},
                    ]
                },
            },
            "collate_fn": {
                "type": "BatchImageCollateFunction",
            },
        },
    }

    summary = module.build_summary(cfg)

    assert summary["Meta"]["task"] == "detection"
    assert summary["Meta"]["num_classes"] == 3
    assert summary["Model"]["backbone"] == "HGNetv2"
    assert summary["Model"]["backbone_cfg"]["name"] == "B4"
    assert summary["Model"]["backbone_cfg"]["local_model_dir"] == "./weight/hgnetv2/"
    assert summary["Model"]["encoder_cfg"]["hidden_dim"] == 256
    assert summary["Model"]["decoder_cfg"]["num_queries"] == 300
    assert summary["Model"]["criterion_cfg"]["weight_dict"]["loss_vfl"] == 1.0
    assert summary["Optimize"]["optimizer"] == "AdamW"
    assert summary["Optimize"]["warmup"] == 500
    assert summary["Optimize"]["optimizer_cfg"]["betas"] == [0.9, 0.999]
    assert summary["Optimize"]["lr_scheduler_cfg"]["milestones"] == [100]
    assert summary["Optimize"]["lr_warmup_scheduler_cfg"]["type"] == "LinearWarmup"
    assert summary["Train"]["transforms"] == [
        "RandomHorizontalFlip",
        "Resize(size=[640, 640])",
    ]
    assert summary["Train"]["dataset_cfg"]["type"] == "CocoDetection"
    assert summary["Train"]["collate_fn_cfg"]["type"] == "BatchImageCollateFunction"
    assert summary["Val"]["dataset"] == "dataset/val/annotations/data.json"
    assert summary["Runtime"]["ram_cache"] is True
    assert summary["Runtime"]["plot_train_batch_freq"] == 3
    assert summary["Runtime"]["use_focal_loss"] is True
    assert "resume" in summary["Runtime"]
    assert summary["Runtime"]["resume"] is None
    assert summary["Scaler"]["enabled"] is True
    assert summary["EMA"]["decay"] == 0.9999
    assert summary["Evaluator"]["iou_types"] == ["bbox"]
    assert summary["Includes"]["files"] == ["../base/optimizer.yml"]


def test_render_summary_uses_section_layout(monkeypatch):
    module = _load_show_yml_param_module(monkeypatch)
    text = module.render_summary(
        {
            "Meta": {
                "task": "detection",
                "output_dir": "./outputs/demo",
            },
            "Model": {
                "model": "DEIM",
                "backbone": "HGNetv2",
                "backbone_cfg": {
                    "name": "B4",
                    "pretrained": False,
                },
                "encoder_cfg": {
                    "hidden_dim": 256,
                    "nhead": 8,
                },
            },
            "Train": {
                "transforms": [
                    "RandomHorizontalFlip",
                    "Resize(size=[640, 640])",
                ]
            },
        },
        use_color=False,
    )

    assert "+----------------------------------------------------------------------------+" in text
    assert "| Meta" in text
    assert ">> task" in text
    assert "output_dir" in text
    assert ">> model" in text
    assert "backbone_cfg" in text
    assert "encoder_cfg" in text
    assert "   - name" in text
    assert "   - pretrained" in text
    assert "   - hidden_dim" in text
    assert "   - nhead" in text
    assert "name=B4" not in text
    assert "* RandomHorizontalFlip" in text
    assert "* Resize(size=[640, 640])" in text


def test_render_summary_can_emit_ansi_colors(monkeypatch):
    module = _load_show_yml_param_module(monkeypatch)
    text = module.render_summary(
        {
            "Meta": {
                "task": "detection",
                "output_dir": "./outputs/demo",
            },
        },
        use_color=True,
    )

    assert "\x1b[" in text
    assert "task" in text
    assert "detection" in text


def test_show_yml_param_cli_defaults_to_summary_output():
    result = subprocess.run(
        [
            sys.executable,
            str(SHOW_YML_PARAM),
            "-c",
            "configs/dfine/dfine_hgnetv2_n_custom.yml",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert "| Meta" in result.stdout
    assert "| Model" in result.stdout
    assert "backbone_cfg" in result.stdout
    assert "decoder_cfg" in result.stdout
    assert "   - name" in result.stdout
    assert "   - hidden_dim" in result.stdout
    assert "   - num_layers" in result.stdout
    assert "\n>> _model" not in result.stdout
    assert "\n   _model" not in result.stdout


def test_show_yml_param_cli_supports_color_always():
    result = subprocess.run(
        [
            sys.executable,
            str(SHOW_YML_PARAM),
            "-c",
            "configs/dfine/dfine_hgnetv2_n_custom.yml",
            "--color",
            "always",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert "\x1b[" in result.stdout
    assert "backbone_cfg" in result.stdout


def test_show_yml_param_cli_supports_full_json_output():
    result = subprocess.run(
        [
            sys.executable,
            str(SHOW_YML_PARAM),
            "-c",
            "configs/dfine/dfine_hgnetv2_n_custom.yml",
            "--full",
            "--format",
            "json",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert '"task": "detection"' in result.stdout
    assert '"train_dataloader"' in result.stdout
