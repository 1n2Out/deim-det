import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import tools.benchmark.get_info as get_info


class GetRGBModalityTensor(nn.Module):
    def forward(self, x):
        return x["rgb"]


class GetNPYModalityTensor(nn.Module):
    def forward(self, x):
        return x["npy"]


class TinyMultimodalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Identity(),
            GetRGBModalityTensor(),
            GetNPYModalityTensor(),
        )

    def forward(self, x):
        return x["rgb"]


class TinySingleModalModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Identity(), nn.Conv2d(3, 4, 1))

    def forward(self, x):
        return self.backbone(x)


class FakeDeployModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.deployed = False

    def deploy(self):
        self.deployed = True
        return self

    def forward(self, x):
        return x


def test_build_profile_model_accepts_direct_ultralytics_yaml(monkeypatch, tmp_path):
    config_path = tmp_path / "dfine-n.yaml"
    config_path.write_text("backbone: []\nencoder: []\ndecoder: []\n", encoding="utf-8")
    calls = {}

    class FakeDEIMMG(FakeDeployModel):
        def __init__(self, *, yaml_path, num_classes, eval_spatial_size):
            super().__init__()
            calls["yaml_path"] = yaml_path
            calls["num_classes"] = num_classes
            calls["eval_spatial_size"] = eval_spatial_size

    monkeypatch.setattr(get_info, "DEIM_MG", FakeDEIMMG)

    model, input_shape = get_info.build_profile_model(
        str(config_path),
        num_classes=3,
        eval_spatial_size=(320, 512),
    )

    assert isinstance(model.model, FakeDEIMMG)
    assert model.model.deployed is True
    assert calls == {
        "yaml_path": str(config_path),
        "num_classes": 3,
        "eval_spatial_size": (320, 512),
    }
    assert input_shape == (1, 3, 320, 512)


def test_build_profile_model_accepts_direct_ov_ultralytics_yaml(monkeypatch, tmp_path):
    config_path = tmp_path / "dfine-n-ov.yaml"
    config_path.write_text(
        """
backbone: []
encoder:
  - [-1, MaxSigmoidAttnBlock, [128, 1, 128]]
decoder:
  - [[0], OVDFINETransformer, {}]
""".strip(),
        encoding="utf-8",
    )
    calls = {}

    class FakeOVDEIMMG(FakeDeployModel):
        def __init__(
            self,
            *,
            yaml_path,
            num_classes,
            eval_spatial_size,
            img_dim,
            text_dim,
            text_adapter_layers,
        ):
            super().__init__()
            calls["yaml_path"] = yaml_path
            calls["num_classes"] = num_classes
            calls["eval_spatial_size"] = eval_spatial_size
            calls["img_dim"] = img_dim
            calls["text_dim"] = text_dim
            calls["text_adapter_layers"] = text_adapter_layers

    monkeypatch.setattr(get_info, "OVDEIM_MG", FakeOVDEIMMG)

    model, input_shape = get_info.build_profile_model(
        str(config_path),
        num_classes=10,
        eval_spatial_size=(640, 640),
        text_dim=768,
        img_dim=None,
        text_adapter_layers=1,
    )

    assert isinstance(model.model, FakeOVDEIMMG)
    assert model.model.deployed is True
    assert calls == {
        "yaml_path": str(config_path),
        "num_classes": 10,
        "eval_spatial_size": (640, 640),
        "img_dim": 128,
        "text_dim": 768,
        "text_adapter_layers": 1,
    }
    assert model.model.text_feats.shape == (10, 768)
    assert input_shape == (1, 3, 640, 640)


def test_profile_model_complexity_uses_calflops_args_for_multimodal(monkeypatch):
    called = {"input_shape": None, "args": None}

    def _fake_calculate_flops(*, model, input_shape=None, args=None, kwargs=None, **_):
        called["input_shape"] = input_shape
        called["args"] = args
        return "1.0G", "0.5G", "1.0M"

    monkeypatch.setattr(get_info, "calculate_flops", _fake_calculate_flops)

    model = TinyMultimodalModel()
    flops, macs, params = get_info.profile_model_complexity(
        model=model,
        input_shape=(1, 3, 16, 16),
        device=torch.device("cpu"),
        print_detailed=False,
    )

    assert flops == "1.0G"
    assert macs == "0.5G"
    assert params >= 0
    assert called["input_shape"] is None
    assert isinstance(called["args"], list) and len(called["args"]) == 1
    mm_input = called["args"][0]
    assert isinstance(mm_input, dict)
    assert set(mm_input.keys()) == {"rgb", "npy"}
    assert mm_input["rgb"].shape[1] == 3
    assert mm_input["npy"].shape[1] == 1


def test_profile_model_complexity_keeps_input_shape_for_single_modal(monkeypatch):
    called = {"input_shape": None}

    def _fake_calculate_flops(*, model, input_shape=None, args=None, kwargs=None, **_):
        called["input_shape"] = input_shape
        assert args is None
        return "2.0G", "1.0G", "2.0M"

    monkeypatch.setattr(get_info, "calculate_flops", _fake_calculate_flops)

    model = TinySingleModalModel()
    flops, macs, params = get_info.profile_model_complexity(
        model=model,
        input_shape=(1, 3, 16, 16),
        device=torch.device("cpu"),
        print_detailed=False,
    )

    assert flops == "2.0G"
    assert macs == "1.0G"
    assert params > 0
    assert called["input_shape"] == (1, 3, 16, 16)


def test_render_profile_report_formats_summary_and_keeps_details():
    raw_output = """
prelude line
------------------------------------- Calculate Flops Results -------------------------------------
Notations:
number of parameters (Params), number of multiply-accumulate operations(MACs),
number of floating-point operations (FLOPs), floating-point operations per second (FLOPS),
fwd FLOPs (model forward propagation FLOPs), bwd FLOPs (model backward propagation FLOPs),
default model backpropagation takes 2.00 times as much computation as forward propagation.

Total Training Params:                                                  17.35 M
fwd MACs:                                                               19.4543 GMACs
fwd FLOPs:                                                              39.067 GFLOPS
fwd+bwd MACs:                                                           58.3629 GMACs
fwd+bwd FLOPs:                                                          117.201 GFLOPS

-------------------------------- Detailed Calculated FLOPs Results --------------------------------
Model_for_flops(
  17.35 M = 100% Params, 19.45 GMACs = 100% MACs, 39.07 GFLOPS = 100% FLOPs
)
""".strip()

    rendered = get_info.render_profile_report(
        raw_output,
        config_path="configs/example.yml",
        input_shape=(1, 3, 640, 640),
        device="cuda",
        flops="39.067 GFLOPS",
        macs="19.4543 GMACs",
        params=17350205,
    )

    assert "configs/example.yml" in rendered
    assert "(1, 3, 640, 640)" in rendered
    assert "cuda" in rendered
    assert "Total Training Params:" not in rendered
    assert "Model_for_flops(" in rendered
    assert "17.35 M = 100% Params" in rendered
    assert "+----------------" in rendered
