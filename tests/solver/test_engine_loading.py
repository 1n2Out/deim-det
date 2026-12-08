import sys
import types
from types import SimpleNamespace

import torch

from engine.solver.det_solver import DetSolver
from train import build_arg_parser


def test_train_parser_accepts_auto_and_obb_modes():
    parser = build_arg_parser()
    auto_args = parser.parse_args(["-c", "tools/tests/dfine.yml", "--test-only", "-p", "model.engine"])
    obb_args = parser.parse_args(["-c", "tools/tests/dfine.yml", "--test-only", "-p", "model.engine", "-m", "obb"])
    assert auto_args.mode == "auto"
    assert obb_args.mode == "obb"


def test_load_engine_model_is_mode_agnostic(monkeypatch):
    class FakeTRTInference:
        def __init__(self, engine_path, device, max_batch_size=32):
            self.engine_path = engine_path
            self.device = device
            self.max_batch_size = max_batch_size

    fake_module = types.ModuleType("tools.inference.detect.trt_inf")
    fake_module.TRTInference = FakeTRTInference
    monkeypatch.setitem(sys.modules, "tools.inference.detect.trt_inf", fake_module)

    solver = object.__new__(DetSolver)
    solver.cfg = SimpleNamespace(path="model.engine")
    solver.device = torch.device("cpu")

    loaded = solver._load_engine_model(mode="obb")
    assert isinstance(loaded["engine"], FakeTRTInference)
    assert loaded["engine"].engine_path == "model.engine"
    assert loaded["engine"].max_batch_size == 1
