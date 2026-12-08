import importlib
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_train_auto():
    sys.modules.pop("train_auto", None)
    return importlib.import_module("train_auto")


def test_build_commands_passes_common_train_args_to_each_config():
    module = _load_train_auto()

    args = module.parse_args(
        [
            "-c",
            "configs/a.yml",
            "configs/b.yml",
            "--use-amp",
            "--use-amp-fallback-fp32",
            "--seed",
            "0",
            "--device",
            "cuda:0",
            "--output-dir",
            "outputs/auto",
            "--summary-dir",
            "runs/auto",
            "--print-method",
            "builtin",
            "--print-rank",
            "0",
            "--update",
            "epoches=2",
            "baseline_log_monitor.enabled=True",
        ]
    )

    commands = module.build_train_commands(args)

    assert commands == [
        [
            sys.executable,
            str(ROOT / "train.py"),
            "-c",
            "configs/a.yml",
            "--device",
            "cuda:0",
            "--seed",
            "0",
            "--use-amp",
            "--use-amp-fallback-fp32",
            "--output-dir",
            "outputs/auto",
            "--summary-dir",
            "runs/auto",
            "--print-method",
            "builtin",
            "--print-rank",
            "0",
            "--update",
            "epoches=2",
            "baseline_log_monitor.enabled=True",
        ],
        [
            sys.executable,
            str(ROOT / "train.py"),
            "-c",
            "configs/b.yml",
            "--device",
            "cuda:0",
            "--seed",
            "0",
            "--use-amp",
            "--use-amp-fallback-fp32",
            "--output-dir",
            "outputs/auto",
            "--summary-dir",
            "runs/auto",
            "--print-method",
            "builtin",
            "--print-rank",
            "0",
            "--update",
            "epoches=2",
            "baseline_log_monitor.enabled=True",
        ],
    ]


def test_build_commands_passes_swanlab_args_to_each_config():
    module = _load_train_auto()

    args = module.parse_args(
        [
            "-c",
            "configs/a.yml",
            "configs/b.yml",
            "--use-swanlab",
            "--swanlab-project",
            "DEIM-Test",
            "--swanlab-run-name",
            "run-a",
            "--swanlab-mode",
            "cloud",
        ]
    )

    commands = module.build_train_commands(args)

    assert commands == [
        [
            sys.executable,
            str(ROOT / "train.py"),
            "-c",
            "configs/a.yml",
            "--use-swanlab",
            "--swanlab-project",
            "DEIM-Test",
            "--swanlab-run-name",
            "run-a",
            "--swanlab-mode",
            "cloud",
        ],
        [
            sys.executable,
            str(ROOT / "train.py"),
            "-c",
            "configs/b.yml",
            "--use-swanlab",
            "--swanlab-project",
            "DEIM-Test",
            "--swanlab-run-name",
            "run-a",
            "--swanlab-mode",
            "cloud",
        ],
    ]


def test_dry_run_prints_commands_without_launching_subprocess(monkeypatch, capsys):
    module = _load_train_auto()
    launched = []
    monkeypatch.setattr(module.subprocess, "run", lambda *args, **kwargs: launched.append(args))

    code = module.main(["-c", "configs/a.yml", "configs/b.yml", "--use-amp", "--dry-run"])

    captured = capsys.readouterr()
    assert code == 0
    assert launched == []
    assert "DRY-RUN" in captured.out
    assert "configs/a.yml" in captured.out
    assert "configs/b.yml" in captured.out
    assert "--use-amp" in captured.out


def test_run_jobs_continues_after_failure_by_default(monkeypatch):
    module = _load_train_auto()
    calls = []
    return_codes = [3, 0]

    def fake_run(command, cwd, check):
        calls.append((command, cwd, check))
        return subprocess.CompletedProcess(command, return_codes.pop(0))

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = module.parse_args(["-c", "configs/a.yml", "configs/b.yml"])

    results = module.run_jobs(args)

    assert [result.returncode for result in results] == [3, 0]
    assert [call[0] for call in calls] == module.build_train_commands(args)
    assert all(call[1] == str(ROOT) for call in calls)
    assert all(call[2] is False for call in calls)


def test_run_jobs_stops_after_failure_when_requested(monkeypatch):
    module = _load_train_auto()
    calls = []

    def fake_run(command, cwd, check):
        calls.append(command)
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    args = module.parse_args(["-c", "configs/a.yml", "configs/b.yml", "--stop-on-fail"])

    results = module.run_jobs(args)

    assert [result.returncode for result in results] == [3]
    assert calls == [module.build_train_commands(args)[0]]


def test_cli_dry_run_executes_from_repo_root():
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "train_auto.py"),
            "-c",
            "configs/a.yml",
            "configs/b.yml",
            "--use-amp",
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert "DRY-RUN" in result.stdout
    assert "configs/a.yml" in result.stdout
    assert "configs/b.yml" in result.stdout
    assert "--use-amp" in result.stdout
