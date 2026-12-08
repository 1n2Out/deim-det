import importlib
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_module(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    sys.modules.pop("tools.visualization.plot_coco_eval_bbox", None)
    return importlib.import_module("tools.visualization.plot_coco_eval_bbox")


def test_load_run_extracts_epoch_ap_and_ap50(tmp_path, monkeypatch):
    module = _load_module(monkeypatch)
    log_file = tmp_path / "log.txt"
    log_file.write_text(
        "\n".join(
            [
                '{"epoch": 0, "test_coco_eval_bbox": [0.10, 0.20]}',
                "",
                '{"epoch": 2, "test_coco_eval_bbox": [0.30, 0.40, 0.50]}',
            ]
        ),
        encoding="utf-8",
    )

    run = module.load_run(log_file)

    assert run.label == tmp_path.name
    assert run.epochs == [0, 2]
    assert run.metrics["ap"] == [0.10, 0.30]
    assert run.metrics["ap50"] == [0.20, 0.40]


def test_resolve_log_path_accepts_experiment_directory(tmp_path, monkeypatch):
    module = _load_module(monkeypatch)
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir()
    log_file = exp_dir / "log.txt"
    log_file.write_text('{"epoch": 1, "test_coco_eval_bbox": [0.1, 0.2]}', encoding="utf-8")

    assert module.resolve_log_path(exp_dir) == log_file


def test_load_run_rejects_missing_ap50_value(tmp_path, monkeypatch):
    module = _load_module(monkeypatch)
    log_file = tmp_path / "log.txt"
    log_file.write_text('{"epoch": 0, "test_coco_eval_bbox": [0.10]}', encoding="utf-8")

    with pytest.raises(ValueError, match="at least 2 values"):
        module.load_run(log_file)


def test_plot_runs_uses_side_by_side_axes_for_ap_and_ap50(tmp_path, monkeypatch):
    module = _load_module(monkeypatch)
    run = module.EvalRun(
        label="exp",
        epochs=[0, 1],
        metrics={"ap": [0.10, 0.20], "ap50": [0.30, 0.40]},
    )
    calls = {}

    class FakeAxis:
        def __init__(self):
            self.title = None
            self.legend_called = False

        def plot(self, *args, **kwargs):
            pass

        def set_title(self, title):
            self.title = title

        def set_xlabel(self, label):
            pass

        def set_ylabel(self, label):
            pass

        def grid(self, *args, **kwargs):
            pass

        def legend(self, *args, **kwargs):
            self.legend_called = True

    class FakeFigure:
        def tight_layout(self):
            pass

        def savefig(self, output_path):
            Path(output_path).write_bytes(b"fake image")

    axes = [FakeAxis(), FakeAxis()]

    def fake_subplots(nrows=1, ncols=1, **kwargs):
        calls["shape"] = (nrows, ncols)
        return FakeFigure(), axes

    monkeypatch.setattr(module.plt, "subplots", fake_subplots)
    monkeypatch.setattr(module.plt, "close", lambda fig: None)

    module.plot_runs([run], tmp_path / "metrics.png", metrics=("ap", "ap50"))

    assert calls["shape"] == (1, 2)
    assert [axis.title for axis in axes] == ["AP", "AP50"]
    assert all(axis.legend_called for axis in axes)


def test_cli_writes_plot_file(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    log_file = tmp_path / "log.txt"
    output_file = tmp_path / "bbox_metrics.png"
    log_file.write_text(
        "\n".join(
            [
                '{"epoch": 0, "test_coco_eval_bbox": [0.10, 0.20]}',
                '{"epoch": 1, "test_coco_eval_bbox": [0.20, 0.30]}',
            ]
        ),
        encoding="utf-8",
    )

    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools" / "visualization" / "plot_coco_eval_bbox.py"),
            str(log_file),
            "--output",
            str(output_file),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert output_file.exists()
    assert output_file.stat().st_size > 0
