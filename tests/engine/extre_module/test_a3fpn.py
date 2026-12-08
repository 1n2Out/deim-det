import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def _load_a3fpn_module():
    try:
        return importlib.import_module("engine.extre_module.custom_nn.neck_module.A3FPN")
    except ModuleNotFoundError:
        return None


def _load_a3fpn_tri_class():
    module = _load_a3fpn_module()
    return getattr(module, "A3FPNTri", None) if module is not None else None


def _build_inputs():
    return [
        torch.randn(2, 32, 40, 40),
        torch.randn(2, 32, 20, 20),
        torch.randn(2, 32, 10, 10),
    ]


def test_a3fpn_tri_is_importable():
    a3fpn_tri_cls = _load_a3fpn_tri_class()
    assert a3fpn_tri_cls is not None, "A3FPNTri should be implemented under custom_nn/neck_module/A3FPN.py"


def test_a3fpn_tri_preserves_p3_p4_p5_shapes():
    a3fpn_tri_cls = _load_a3fpn_tri_class()
    assert a3fpn_tri_cls is not None, "A3FPNTri should be implemented under custom_nn/neck_module/A3FPN.py"

    module = a3fpn_tri_cls([32, 32, 32], 32, using_resampling=False)
    outputs = module(_build_inputs())

    assert isinstance(outputs, (list, tuple))
    assert len(outputs) == 3
    assert outputs[0].shape == (2, 32, 40, 40)
    assert outputs[1].shape == (2, 32, 20, 20)
    assert outputs[2].shape == (2, 32, 10, 10)


def test_split_a3fpn_path_matches_a3fpn_tri_outputs_when_weights_are_shared():
    module = _load_a3fpn_module()
    a3fpn_tri_cls = getattr(module, "A3FPNTri", None) if module is not None else None
    a3fusion2_cls = getattr(module, "A3Fusion2", None) if module is not None else None
    a3fusion3_cls = getattr(module, "A3Fusion3", None) if module is not None else None
    a3conv_cls = getattr(module, "A3Conv", None) if module is not None else None

    assert a3fpn_tri_cls is not None, "A3FPNTri should be implemented under custom_nn/neck_module/A3FPN.py"
    assert a3fusion2_cls is not None, "A3Fusion2 should be implemented under custom_nn/neck_module/A3FPN.py"
    assert a3fusion3_cls is not None, "A3Fusion3 should be implemented under custom_nn/neck_module/A3FPN.py"
    assert a3conv_cls is not None, "A3Conv should be implemented under custom_nn/neck_module/A3FPN.py"

    torch.manual_seed(0)
    tri = a3fpn_tri_cls([32, 32, 32], 32, using_resampling=False).eval()
    fusion2_level0 = a3fusion2_cls(0, [32, 32], using_resampling=False).eval()
    fusion2_level1 = a3fusion2_cls(1, [32, 32], using_resampling=False).eval()
    fusion3_level0 = a3fusion3_cls(0, [32, 32, 32], using_resampling=False).eval()
    fusion3_level1 = a3fusion3_cls(1, [32, 32, 32], using_resampling=False).eval()
    fusion3_level2 = a3fusion3_cls(2, [32, 32, 32], using_resampling=False).eval()
    output_conv0 = a3conv_cls(32, 32, 3, 1, 1).eval()
    output_conv1 = a3conv_cls(32, 32, 3, 1, 1).eval()
    output_conv2 = a3conv_cls(32, 32, 3, 1, 1).eval()

    fusion2_level0.load_state_dict(tri.a3fpn_2_level0.state_dict())
    fusion2_level1.load_state_dict(tri.a3fpn_2_level1.state_dict())
    fusion3_level0.load_state_dict(tri.a3fpn_3_level0.state_dict())
    fusion3_level1.load_state_dict(tri.a3fpn_3_level1.state_dict())
    fusion3_level2.load_state_dict(tri.a3fpn_3_level2.state_dict())
    output_conv0.load_state_dict(tri.output_convs[0].state_dict())
    output_conv1.load_state_dict(tri.output_convs[1].state_dict())
    output_conv2.load_state_dict(tri.output_convs[2].state_dict())

    p3, p4, p5 = _build_inputs()
    expected_outputs = tri((p3, p4, p5))

    p4_seed = fusion2_level0((p4, p5))
    p5_seed = fusion2_level1((p4, p5))
    out_p3 = fusion3_level0((p3, p4_seed, p5_seed))
    out_p4 = fusion3_level1((p3, p4_seed, p5_seed))
    out_p5 = fusion3_level2((p3, p4_seed, p5_seed))
    actual_outputs = [output_conv0(out_p3), output_conv1(out_p4), output_conv2(out_p5)]

    for expected, actual in zip(expected_outputs, actual_outputs):
        assert torch.allclose(expected, actual, atol=1e-6, rtol=1e-5)


def test_a3fpn_script_examples_run_successfully():
    script_path = ROOT / "engine" / "extre_module" / "custom_nn" / "neck_module" / "A3FPN.py"
    result = subprocess.run(
        [sys.executable, str(script_path)],
        capture_output=True,
        text=True,
        check=False,
        cwd=str(ROOT),
    )

    assert result.returncode == 0, result.stderr
    assert "A3Conv" in result.stdout
    assert "A3Fusion2" in result.stdout
    assert "A3Fusion3" in result.stdout
    assert "A3FPNTri" in result.stdout


@pytest.mark.skipif(
    importlib.util.find_spec("compile_module.DCNv4_op.DCNv4") is None,
    reason="compiled DCNv4 extension is not importable in this environment",
)
def test_a3fpn_tri_resampling_path_preserves_shapes_when_dcnv4_available():
    a3fpn_tri_cls = _load_a3fpn_tri_class()
    assert a3fpn_tri_cls is not None, "A3FPNTri should be implemented under custom_nn/neck_module/A3FPN.py"

    module = a3fpn_tri_cls([32, 32, 32], 32, using_resampling=True)
    outputs = module(_build_inputs())

    assert outputs[0].shape == (2, 32, 40, 40)
    assert outputs[1].shape == (2, 32, 20, 20)
    assert outputs[2].shape == (2, 32, 10, 10)
