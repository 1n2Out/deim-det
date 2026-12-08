import importlib
import subprocess
import sys
import types
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_compare_yml_module(monkeypatch):
    fake_engine_core = types.ModuleType("engine.core")
    fake_engine_core.YAMLConfig = object

    monkeypatch.setitem(sys.modules, "engine.core", fake_engine_core)
    sys.modules.pop("tools.utils.compare_yml", None)
    return importlib.import_module("tools.utils.compare_yml")


def test_diff_configs_reports_changed_added_and_removed(monkeypatch):
    module = _load_compare_yml_module(monkeypatch)

    left = {
        "task": "detection",
        "use_amp": False,
        "train_dataloader": {
            "total_batch_size": 16,
            "dataset": {
                "ann_file": "data/a.json",
            },
        },
        "optimizer": {
            "type": "AdamW",
            "params": [
                {"params": "backbone", "lr": 0.0001},
                {"params": "head", "lr": 0.001},
            ],
        },
        "HGNetv2": {
            "name": "N",
            "pretrained": False,
        },
    }
    right = {
        "task": "detection",
        "use_amp": True,
        "train_dataloader": {
            "total_batch_size": 32,
            "dataset": {
                "ann_file": "data/b.json",
            },
        },
        "optimizer": {
            "type": "AdamW",
            "params": [
                {"params": "backbone", "lr": 0.0001},
            ],
        },
        "HGNetv2": {
            "name": "S",
            "pretrained": True,
        },
        "ema": {
            "decay": 0.9999,
        },
    }

    diff = module.diff_configs(left, right)

    assert diff["changed"] == [
        ("HGNetv2.name", "N", "S"),
        ("HGNetv2.pretrained", False, True),
        ("train_dataloader.dataset.ann_file", "data/a.json", "data/b.json"),
        ("train_dataloader.total_batch_size", 16, 32),
        ("use_amp", False, True),
    ]
    assert diff["added"] == [
        ("ema", {"decay": 0.9999}),
    ]
    assert diff["removed"] == [
        ("optimizer.params[1]", {"params": "head", "lr": 0.001}),
    ]


def test_render_diff_outputs_readable_sections(monkeypatch):
    module = _load_compare_yml_module(monkeypatch)

    text = module.render_diff(
        "configs/a.yml",
        "configs/b.yml",
        {
            "changed": [
                ("num_classes", 10, 12),
                ("use_amp", False, True),
            ],
            "added": [
                ("ema.decay", 0.9999),
            ],
            "removed": [
                ("optimizer.params[1]", {"params": "head", "lr": 0.001}),
            ],
        },
        use_color=False,
    )

    assert "Comparing:" in text
    assert "A: configs/a.yml" in text
    assert "B: configs/b.yml" in text
    assert "Changed:" in text
    assert "num_classes: 10 -> 12" in text
    assert "use_amp: false -> true" in text
    assert "Added in B:" in text
    assert 'ema.decay: 0.9999' in text
    assert "Removed from B:" in text
    assert 'optimizer.params[1]: {"params": "head", "lr": 0.001}' in text


def test_render_diff_reports_no_difference(monkeypatch):
    module = _load_compare_yml_module(monkeypatch)

    text = module.render_diff(
        "configs/a.yml",
        "configs/b.yml",
        {
            "changed": [],
            "added": [],
            "removed": [],
        },
        use_color=False,
    )

    assert "No differences found." in text


def test_load_final_config_ignores_include_metadata(monkeypatch):
    module = _load_compare_yml_module(monkeypatch)

    class FakeYAMLConfig:
        def __init__(self, cfg_path, resume=None):
            self.yaml_cfg = {
                "__include__": ["base.yml"],
                "model": "DEIM_MG",
            }

    monkeypatch.setattr(module, "YAMLConfig", FakeYAMLConfig)

    assert module.load_final_config("configs/model.yml") == {"model": "DEIM_MG"}


def test_render_diff_can_emit_ansi_colors(monkeypatch):
    module = _load_compare_yml_module(monkeypatch)

    text = module.render_diff(
        "configs/a.yml",
        "configs/b.yml",
        {
            "changed": [
                ("use_amp", False, True),
            ],
            "added": [
                ("ema.decay", 0.9999),
            ],
            "removed": [
                ("optimizer.params[1]", {"params": "head", "lr": 0.001}),
            ],
        },
        use_color=True,
    )

    assert module.BLUE in text
    assert module.YELLOW in text
    assert module.GREEN in text
    assert module.RED in text
    assert module.ORANGE in text
    assert module.RESET in text
    assert "use_amp" in text
    assert "false" in text
    assert "true" in text


def test_compare_yml_cli_reports_merged_differences():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "utils" / "compare_yml.py"),
            "configs/dfine/dfine_hgnetv2_n_custom.yml",
            "configs/dfine/dfine_hgnetv2_s_custom.yml",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert "Comparing:" in result.stdout
    assert "Changed:" in result.stdout
    assert "HGNetv2.return_idx[0]" in result.stdout
    assert "HybridEncoder.in_channels[0]" in result.stdout
    assert "optimizer.params[0].lr" in result.stdout
    assert "\x1b[" in result.stdout
