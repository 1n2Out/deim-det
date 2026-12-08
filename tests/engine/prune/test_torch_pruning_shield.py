"""Guard tests: the vendored torch_pruning must not be shadowed or mixed with the official package."""

import re
import subprocess
import sys
from pathlib import Path

import engine.prune
import engine.prune.torch_pruning


PROJECT_ROOT = Path(__file__).resolve().parents[3]
VENDORED_DIR = PROJECT_ROOT / "engine" / "prune" / "torch_pruning"


def test_bare_import_resolves_to_vendored_copy():
    assert sys.modules["torch_pruning"] is engine.prune.torch_pruning
    import torch_pruning

    assert torch_pruning is engine.prune.torch_pruning


def test_vendored_tree_has_no_absolute_torch_pruning_imports():
    pattern = re.compile(r"^\s*(?:import torch_pruning|from torch_pruning)", re.MULTILINE)
    offenders = [
        str(path.relative_to(PROJECT_ROOT))
        for path in VENDORED_DIR.rglob("*.py")
        if pattern.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == [], f"vendored tree must use relative imports only: {offenders}"


def _run_python(code: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )


def test_official_package_cannot_shadow_vendored_copy():
    result = _run_python(
        "import engine.prune;"
        "import torch_pruning;"
        "assert 'engine/prune/torch_pruning' in torch_pruning.__file__.replace('\\\\', '/'),"
        " torch_pruning.__file__"
    )
    assert result.returncode == 0, result.stderr


def test_preexisting_official_module_is_replaced_with_warning():
    result = _run_python(
        "import sys, types;"
        "fake = types.ModuleType('torch_pruning');"
        "fake.__file__ = '/site-packages/torch_pruning/__init__.py';"
        "sys.modules['torch_pruning'] = fake;"
        "import engine.prune, engine.prune.torch_pruning as tp;"
        "assert sys.modules['torch_pruning'] is tp;"
        "print('SHIELD_WARNING_OK')"
    )
    assert result.returncode == 0, result.stderr
    assert "SHIELD_WARNING_OK" in result.stdout
    assert "/site-packages/torch_pruning/__init__.py" in result.stdout
