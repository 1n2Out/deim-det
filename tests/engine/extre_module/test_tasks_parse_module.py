import sys
from pathlib import Path
import importlib

import numpy as np
import pytest
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine.extre_module.tasks as tasks
from engine.backbone.hgnetv2 import HGNetv2, filter_loadable_state_dict


class _FakeFeatureInfo:
    def channels(self):
        return [48, 96]


class _FakeTimmBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.feature_info = _FakeFeatureInfo()


def test_filter_loadable_state_dict_keeps_only_matching_keys_and_shapes():
    model = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3))
    model_state = model.state_dict()
    pretrained_state = {
        "0.weight": torch.randn_like(model_state["0.weight"]),
        "0.bias": torch.randn(5),
        "1.weight": torch.randn_like(model_state["1.weight"]),
        "missing.weight": torch.randn(2, 2),
    }

    filtered_state = filter_loadable_state_dict(model_state, pretrained_state)

    assert set(filtered_state.keys()) == {"0.weight", "1.weight"}
    assert torch.equal(filtered_state["0.weight"], pretrained_state["0.weight"])
    assert torch.equal(filtered_state["1.weight"], pretrained_state["1.weight"])


def test_parse_module_timm_string_defaults_pretrained_false_when_args_empty(monkeypatch):
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        return _FakeTimmBackbone()

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, _ = tasks.parse_module(
        d={},
        i=0,
        f=-1,
        m="mobilenetv4_conv_small_050",
        args=[],
        ch=[3],
    )

    assert isinstance(module, _FakeTimmBackbone)
    assert channels == [48, 96]
    assert called["name"] == "mobilenetv4_conv_small_050"
    assert called["pretrained"] is False
    assert called["features_only"] is True


def test_parse_module_builds_hgnetv2_backbone_from_local_import(monkeypatch):
    def _fake_create_model(*_args, **_kwargs):
        raise AssertionError("parse_module should resolve HGNetv2 from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=-1,
        m="HGNetv2",
        args={
            "name": "B0",
            "return_idx": [1, 2, 3],
            "pretrained": False,
            "freeze_at": -1,
            "freeze_norm": False,
            "use_lab": True,
            "local_model_dir": "weight/hgnetv2/",
        },
        ch=[3],
    )

    assert isinstance(module, HGNetv2)
    assert channels == [256, 512, 1024]
    assert parsed_args["name"] == "B0"
    assert parsed_args["return_idx"] == [1, 2, 3]


def test_parse_module_builds_dqs_decoder_with_direct_yaml_channel_injection():
    module, _, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="DQSDFINETransformer",
        args={
            "feat_strides": [16, 32],
            "hidden_dim": 128,
            "num_levels": 2,
            "num_layers": 1,
            "num_points": [6, 6],
            "dim_feedforward": 512,
            "using_densitymap_iter": 10000,
            "using_dynamic_query": True,
        },
        ch=[128, 128],
        nc=3,
        eval_spatial_size=(640, 640),
    )

    assert isinstance(module, tasks.DQSDFINETransformer)
    assert parsed_args["feat_channels"] == [128, 128]
    assert parsed_args["num_classes"] == 3
    assert parsed_args["eval_spatial_size"] == (640, 640)


def test_parse_model_returns_decoder_input_meta():
    model_cfg = {
        "backbone": [[-1, "nn.Identity", []]],
        "encoder": [],
        "decoder": [
            [
                [0],
                "DFINETransformer",
                {
                    "feat_strides": [8],
                    "hidden_dim": 32,
                    "num_levels": 1,
                    "num_layers": 1,
                    "num_points": [1],
                    "dim_feedforward": 64,
                    "num_denoising": 0,
                },
            ]
        ],
    }

    _, _, _, _, decoder_meta = tasks.parse_model(
        model_cfg, ch=3, nc=3, eval_spatial_size=(32, 32), verbose=False
    )

    assert decoder_meta == {"feat_channels": [3], "feat_strides": [8]}


@pytest.mark.parametrize(
    ("yaml_key", "decoder_cls", "expected_attr", "expected_head"),
    [
        ("o2m_c", nn.Identity, "o2m_c", "O2MCHead"),
        ("o2m_obb_c", tasks.OBBDFINETransformer, "o2m_obb_c", "O2MCOBBHead"),
        ("o2m_obb_c", tasks.OVOBBDFINETransformer, "o2m_obb_c", "O2MCOBBHead"),
    ],
)
def test_deim_mg_selects_o2m_head_from_yaml_key(monkeypatch, yaml_key, decoder_cls, expected_attr, expected_head):
    decoder = decoder_cls.__new__(decoder_cls)
    nn.Module.__init__(decoder)
    decoder.angle_factor = 2.5

    monkeypatch.setattr(tasks, "yaml_load", lambda _path: {yaml_key: True})
    monkeypatch.setattr(
        tasks,
        "parse_model",
        lambda *_args, **_kwargs: (
            nn.Sequential(),
            nn.Sequential(),
            decoder,
            [],
            {"feat_channels": [8], "feat_strides": [8]},
        ),
    )

    model = tasks.DEIM_MG("unused.yaml", num_classes=3, eval_spatial_size=(32, 32))

    head = getattr(model, expected_attr)
    assert type(head).__name__ == expected_head
    if expected_head == "O2MCOBBHead":
        assert head.angle_factor == 2.5


def test_parse_module_builds_obb_dfine_decoder_with_direct_yaml_channel_injection(monkeypatch):
    def _fake_create_model(*_args, **_kwargs):
        raise AssertionError("parse_module should resolve OBBDFINETransformer from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, _, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="OBBDFINETransformer",
        args={
            "feat_strides": [16, 32],
            "hidden_dim": 128,
            "num_levels": 2,
            "num_layers": 1,
            "num_points": [6, 6],
            "dim_feedforward": 512,
        },
        ch=[128, 128],
        nc=3,
        eval_spatial_size=(640, 640),
    )

    assert isinstance(module, tasks.OBBDFINETransformer)
    assert parsed_args["feat_channels"] == [128, 128]
    assert parsed_args["num_classes"] == 3
    assert parsed_args["eval_spatial_size"] == (640, 640)


def test_parse_module_builds_ov_obb_dfine_decoder_with_direct_yaml_channel_injection(monkeypatch):
    def _fake_create_model(*_args, **_kwargs):
        raise AssertionError("parse_module should resolve OVOBBDFINETransformer from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, _, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="OVOBBDFINETransformer",
        args={
            "feat_strides": [16, 32],
            "hidden_dim": 128,
            "num_levels": 2,
            "num_layers": 1,
            "num_points": [6, 6],
            "dim_feedforward": 512,
        },
        ch=[128, 128],
        nc=3,
        eval_spatial_size=(640, 640),
    )

    assert isinstance(module, tasks.OVOBBDFINETransformer)
    assert parsed_args["feat_channels"] == [128, 128]
    assert parsed_args["num_classes"] == 3
    assert parsed_args["eval_spatial_size"] == (640, 640)


def test_parse_module_builds_cidaf_with_featurefusion_channel_rules(monkeypatch):
    try:
        cidaf_module = importlib.import_module("engine.extre_module.custom_nn.featurefusion.CIDAF")
    except ModuleNotFoundError:
        cidaf_module = None

    cidaf_cls = getattr(cidaf_module, "CIDAF", None) if cidaf_module is not None else None
    assert cidaf_cls is not None, "CIDAF should be implemented before parse_module can build it"

    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        return _FakeTimmBackbone()

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="CIDAF",
        args=[24],
        ch=[32, 16],
    )

    assert isinstance(module, cidaf_cls)
    assert channels == 24
    assert parsed_args[0] == [32, 16]
    assert called == {}


def test_parse_module_builds_wdaf_with_featurefusion_channel_rules(monkeypatch):
    try:
        wdaf_module = importlib.import_module("engine.extre_module.custom_nn.featurefusion.WDAF")
    except ModuleNotFoundError:
        wdaf_module = None

    wdaf_cls = getattr(wdaf_module, "WDAF", None) if wdaf_module is not None else None
    assert wdaf_cls is not None, "WDAF should be implemented before parse_module can build it"

    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        return _FakeTimmBackbone()

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="WDAF",
        args=[24],
        ch=[32, 16],
    )

    assert isinstance(module, wdaf_cls)
    assert channels == 24
    assert parsed_args[0] == [32, 16]
    assert called == {}


def test_parse_module_builds_faenet_as_first_layer_preprocessor(monkeypatch):
    faenet_module = importlib.import_module("engine.extre_module.custom_nn.featurepreprocess.FAENet")
    faenet_cls = getattr(faenet_module, "FAENet")
    called = {}

    def _fake_gaussian_kernel(kernel_size, sigma):
        return np.ones((kernel_size, 1), dtype=np.float32) / kernel_size

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve FAENet from local imports, not timm")

    monkeypatch.setattr(faenet_module.cv2, "getGaussianKernel", _fake_gaussian_kernel, raising=False)
    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=-1,
        m="FAENet",
        args=[],
        ch=[3],
    )

    assert isinstance(module, faenet_cls)
    assert channels == 3
    assert parsed_args == []
    assert called == {}


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name", "args", "expected_channels"),
    [
        ("MLCA", "engine.extre_module.custom_nn.attention.mlca", "MLCA", [], 16),
        ("AGIDWC", "engine.extre_module.custom_nn.conv_module.AGIDWC", "AGIDWC", [32], 32),
        ("CKConv", "engine.extre_module.custom_nn.conv_module.CKConv", "CKConv", [32], 32),
        ("EDDConv", "engine.extre_module.custom_nn.conv_module.EDDConv", "EDDConv", [32], 32),
        ("ConvAttn", "engine.extre_module.custom_nn.conv_module.ConvAttn", "ConvAttn", [32, 13], 32),
        ("MBRConv5", "engine.extre_module.custom_nn.conv_module.MBRConv", "MBRConv5", [32], 32),
        ("MSIDWC", "engine.extre_module.custom_nn.conv_module.MSIDWC", "MSIDWC", [32], 32),
    ],
)
def test_parse_module_builds_attention_and_conv_module_main_targets(
    module_name,
    module_path,
    class_name,
    args,
    expected_channels,
    monkeypatch,
):
    target_module = importlib.import_module(module_path)
    target_cls = getattr(target_module, class_name)
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve custom_nn modules from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=args.copy(),
        ch=[16],
    )

    assert isinstance(module, target_cls)
    assert channels == expected_channels
    assert parsed_args[0] == 16
    assert called == {}


def test_parse_module_builds_simconv_with_output_channels(monkeypatch):
    simconv_cls = importlib.import_module(
        "engine.extre_module.custom_nn.conv_module.SimConv"
    ).SimConv
    assert hasattr(tasks, "SimConv"), "SimConv should be registered in custom_nn imports"
    monkeypatch.setattr(
        tasks.timm, "create_model",
        lambda *_args, **_kwargs: pytest.fail("SimConv must resolve from local imports"),
    )

    module, channels, _, parsed_args = tasks.parse_module(
        d={}, i=0, f=0, m="SimConv", args=[32], ch=[16]
    )

    assert isinstance(module, simconv_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]
    assert module(torch.randn(1, 16, 8, 8)).shape == (1, 32, 8, 8)


def test_parse_module_builds_scagate_with_featurefusion_channels(monkeypatch):
    scagate_cls = importlib.import_module(
        "engine.extre_module.custom_nn.featurefusion.SCAGate"
    ).SCAGate
    assert hasattr(tasks, "SCAGate"), "SCAGate should be registered in custom_nn imports"
    monkeypatch.setattr(
        tasks.timm, "create_model",
        lambda *_args, **_kwargs: pytest.fail("SCAGate must resolve from local imports"),
    )

    module, channels, _, parsed_args = tasks.parse_module(
        d={}, i=0, f=[0, 1], m="SCAGate", args=[32], ch=[16, 24]
    )

    assert isinstance(module, scagate_cls)
    assert channels == 32
    assert parsed_args[:2] == [[16, 24], 32]
    assert module([torch.randn(1, 16, 4, 4), torch.randn(1, 24, 8, 8)]).shape == (
        1, 32, 8, 8
    )


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name", "args"),
    [
        ("BCIM", "engine.extre_module.custom_nn.module.BCIM", "BCIM", [32, 2]),
        ("AMCM", "engine.extre_module.custom_nn.module.AMCM", "AMCM", [32]),
        ("DGCM", "engine.extre_module.custom_nn.module.DGCM", "DGCM", [32]),
        ("EFCM", "engine.extre_module.custom_nn.module.EFCM", "EFCM", [32]),
        (
            "PKINetV2Block",
            "engine.extre_module.custom_nn.module.PKIBlockV2",
            "PKINetV2Block",
            [32],
        ),
    ],
)
def test_parse_module_builds_custom_nn_module_targets_with_module_channel_rules(
    module_name,
    module_path,
    class_name,
    args,
    monkeypatch,
):
    target_module = importlib.import_module(module_path)
    target_cls = getattr(target_module, class_name)
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve custom_nn module targets from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=args.copy(),
        ch=[16],
    )

    assert isinstance(module, target_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]
    assert target_cls in tasks.CUSTOM_NN_MODULES
    assert called == {}


@pytest.mark.parametrize(
    ("module_name", "module_path"),
    [
        ("DTPGC", "engine.extre_module.custom_nn.text_fusion.DTPGC"),
        ("GAMSDG", "engine.extre_module.custom_nn.text_fusion.GAMSDG"),
        ("SCPGA", "engine.extre_module.custom_nn.text_fusion.SCPGA"),
    ],
)
def test_parse_module_builds_text_fusion_modules_with_module_channel_rules(module_name, module_path):
    target_module = importlib.import_module(module_path)
    target_cls = getattr(target_module, module_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=[32, 1, 32],
        ch=[16],
    )

    assert isinstance(module, target_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]
    assert target_cls in tasks.CUSTOM_NN_MODULES
    assert isinstance(module, tasks.TEXT_GUIDED_MODULES)

    x = torch.randn(2, 16, 8, 8)
    guide = torch.randn(2, 5, 32)
    assert module(x, guide).shape == (2, 32, 8, 8)


def test_parse_module_builds_cbims_with_block_channel_rules(monkeypatch):
    block_module = importlib.import_module("engine.extre_module.custom_nn.block.CBIMS")
    block_cls = getattr(block_module, "CBIMS")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve CBIMS from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="CBIMS",
        args=[32, 3, 1],
        ch=[16],
    )

    assert isinstance(module, block_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]
    assert called == {}


def test_parse_module_builds_dmssp_with_downsample_channel_rules(monkeypatch):
    module_module = importlib.import_module("engine.extre_module.custom_nn.downsample.DMSSP")
    module_cls = getattr(module_module, "DMSSP")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve DMSSP from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="DMSSP",
        args=[32],
        ch=[16],
    )

    assert isinstance(module, module_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]
    assert tasks.DMSSP not in tasks.CUSTOM_NN_MODULES
    assert called == {}


@pytest.mark.parametrize(
    ("module_name", "module_path", "args", "expected_channels", "expected_args"),
    [
        ("MSAD", "engine.extre_module.custom_nn.downsample.MSAD", [24], 24, [16, 24]),
        ("WaveletDownsample", "engine.extre_module.custom_nn.downsample.WaveletDownsample", [24], 24, [16, 24]),
        ("ACE", "engine.extre_module.custom_nn.transformer.ACE", [4], 16, [16, 4]),
        ("SpatialEnhancedAttention", "engine.extre_module.custom_nn.transformer.SpatialEnhancedAttention", [4], 16, [16, 4]),
        ("WACGA", "engine.extre_module.custom_nn.transformer.WACGA", [4], 16, [16, 4]),
    ],
)
def test_parse_module_builds_new_local_downsample_and_transformer_modules(
    monkeypatch, module_name, module_path, args, expected_channels, expected_args
):
    module_cls = getattr(importlib.import_module(module_path), module_name)
    assert hasattr(tasks, module_name), f"{module_name} is not registered in custom_nn imports"

    def _fake_create_model(*_args, **_kwargs):
        raise AssertionError("parse_module should resolve local modules, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)
    module, channels, _, parsed_args = tasks.parse_module(
        d={}, i=0, f=0, m=module_name, args=args, ch=[16]
    )

    assert isinstance(module, module_cls)
    assert channels == expected_channels
    assert parsed_args[:2] == expected_args


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name"),
    [
        ("MSCRM", "engine.extre_module.custom_nn.featurefusion.MSCRM", "MSCRM"),
        ("ERM", "engine.extre_module.custom_nn.featurefusion.ERM", "ERM"),
        ("DCGRM", "engine.extre_module.custom_nn.featurefusion.DCGRM", "DCGRM"),
        ("FAAFusion", "engine.extre_module.custom_nn.featurefusion.FAAFusion", "FAAFusion"),
        ("MultiScaleGatedAttn", "engine.extre_module.custom_nn.featurefusion.msga", "MultiScaleGatedAttn"),
        ("ContextGuideFusionModule", "engine.extre_module.custom_nn.featurefusion.cgfm", "ContextGuideFusionModule"),
        ("MFPM", "engine.extre_module.custom_nn.featurefusion.MFPM", "MFPM"),
        (
            "LowFrequencyFeatureFusion",
            "engine.extre_module.custom_nn.featurefusion.LowFrequencyFeatureFusion",
            "LowFrequencyFeatureFusion",
        ),
        ("HFFE", "engine.extre_module.custom_nn.featurefusion.HFFE", "HFFE"),
        ("CAFM", "engine.extre_module.custom_nn.featurefusion.CAFM", "CAFM"),
        ("CFDM", "engine.extre_module.custom_nn.featurefusion.CFDM", "CFDM"),
        ("DynamicAlignFusion", "engine.extre_module.custom_nn.featurefusion.DAF", "DynamicAlignFusion"),
        ("GDSAFusion", "engine.extre_module.custom_nn.featurefusion.GDSAFusion", "GDSAFusion"),
        ("LCA", "engine.extre_module.custom_nn.featurefusion.LCA", "LCA"),
        ("HAFFormer", "engine.extre_module.custom_nn.featurefusion.HAFFormer", "HAFFormer"),
        ("WFU", "engine.extre_module.custom_nn.featurefusion.wfu", "WFU"),
        ("WFAM", "engine.extre_module.custom_nn.featurefusion.WFAM", "WFAM"),
        ("DPCF", "engine.extre_module.custom_nn.featurefusion.DPCF", "DPCF"),
        ("SFSFusion", "engine.extre_module.custom_nn.featurefusion.SFSFusion", "SFSFusion"),
        ("LPRMAlignUpModule", "engine.extre_module.custom_nn.featurefusion.LPRM", "LPRMAlignUpModule"),
        ("MAFusion", "engine.extre_module.custom_nn.featurefusion.MAFusion", "MAFusion"),
    ],
)
def test_parse_module_builds_standard_featurefusion_modules(module_name, module_path, class_name, monkeypatch):
    feature_module = importlib.import_module(module_path)
    feature_cls = getattr(feature_module, class_name)
    called = {}

    if module_name == "LPRMAlignUpModule":
        class _FakeCARAFE(nn.Module):
            def __init__(self, *_args, **_kwargs):
                super().__init__()

            def forward(self, value_feat, _mask):
                return value_feat

        monkeypatch.setattr(feature_module, "CARAFE", _FakeCARAFE)

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        return _FakeTimmBackbone()

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m=module_name,
        args=[32],
        ch=[32, 32],
    )

    assert isinstance(module, feature_cls)
    assert channels == 32
    assert parsed_args[0] == [32, 32]
    assert called == {}


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name"),
    [
        ("DPAS", "engine.extre_module.custom_nn.stem.DPAS", "DPAS"),
        ("LoGStem", "engine.extre_module.custom_nn.stem.LoG", "LoGStem"),
        ("ODALStem", "engine.extre_module.custom_nn.stem.ODALStem", "ODALStem"),
        ("RepStem", "engine.extre_module.custom_nn.stem.RepStem", "RepStem"),
        ("SRFD", "engine.extre_module.custom_nn.stem.SRFD", "SRFD"),
        ("WGFS", "engine.extre_module.custom_nn.stem.WGFS", "WGFS"),
    ],
)
def test_parse_module_builds_stem_modules_with_input_channel_compatibility(module_name, module_path, class_name):
    stem_module = importlib.import_module(module_path)
    stem_cls = getattr(stem_module, class_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=-1,
        m=module_name,
        args=[16],
        ch=[3],
    )

    assert isinstance(module, stem_cls)
    assert channels == 16
    assert parsed_args[:2] == [3, 16]


def test_parse_module_builds_pst_with_featurefusion_channel_rules(monkeypatch):
    pst_module = importlib.import_module("engine.extre_module.custom_nn.featurefusion.PST")
    pst_cls = getattr(pst_module, "PST")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        return _FakeTimmBackbone()

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="PST",
        args=[64],
        ch=[32, 64],
    )

    assert isinstance(module, pst_cls)
    assert channels == 64
    assert parsed_args[:3] == [32, 64, 64]
    assert called == {}


def test_parse_module_builds_csfcn_as_two_feature_outputs(monkeypatch):
    csfcn_module = importlib.import_module("engine.extre_module.custom_nn.featurefusion.CSFCN")
    csfcn_cls = getattr(csfcn_module, "CSFCN")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        return _FakeTimmBackbone()

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="CSFCN",
        args=[32],
        ch=[32, 64],
    )

    assert isinstance(module, csfcn_cls)
    assert channels == [32, 32]
    assert parsed_args == [[32, 64], 32]
    assert called == {}


def test_parse_module_builds_freq_lawds_with_single_input_channel_rules():
    try:
        freq_module = importlib.import_module("engine.extre_module.custom_nn.downsample.FreqLAWDS")
    except ModuleNotFoundError:
        freq_module = None

    freq_cls = getattr(freq_module, "FreqLAWDS", None) if freq_module is not None else None
    assert freq_cls is not None, "FreqLAWDS should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="FreqLAWDS",
        args=[24],
        ch=[16],
    )

    assert isinstance(module, freq_cls)
    assert channels == 24
    assert parsed_args[:2] == [16, 24]


def test_parse_module_builds_router_lawds_with_single_input_channel_rules():
    try:
        router_module = importlib.import_module("engine.extre_module.custom_nn.downsample.RouterLAWDS")
    except ModuleNotFoundError:
        router_module = None

    router_cls = getattr(router_module, "RouterLAWDS", None) if router_module is not None else None
    assert router_cls is not None, "RouterLAWDS should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="RouterLAWDS",
        args=[24],
        ch=[16],
    )

    assert isinstance(module, router_cls)
    assert channels == 24
    assert parsed_args[:2] == [16, 24]


def test_parse_module_builds_edge_lawds_with_single_input_channel_rules():
    try:
        edge_module = importlib.import_module("engine.extre_module.custom_nn.downsample.EdgeLAWDS")
    except ModuleNotFoundError:
        edge_module = None

    edge_cls = getattr(edge_module, "EdgeLAWDS", None) if edge_module is not None else None
    assert edge_cls is not None, "EdgeLAWDS should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="EdgeLAWDS",
        args=[24],
        ch=[16],
    )

    assert isinstance(module, edge_cls)
    assert channels == 24
    assert parsed_args[:2] == [16, 24]


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name"),
    [
        ("ADown", "engine.extre_module.custom_nn.downsample.ADown", "ADown"),
        ("DRFD", "engine.extre_module.custom_nn.downsample.DRFD", "DRFD"),
        ("FSCGD", "engine.extre_module.custom_nn.downsample.FSCGD", "FSCGD"),
        ("FSConv", "engine.extre_module.custom_nn.downsample.FSConv", "FSConv"),
        ("HWD", "engine.extre_module.custom_nn.downsample.HWD", "HWD"),
        ("SPDConv", "engine.extre_module.custom_nn.downsample.SPDConv", "SPDConv"),
        ("V7DownSampling", "engine.extre_module.custom_nn.downsample.YOLOV7Down", "V7DownSampling"),
        ("ContextGuidedBlock_Down", "engine.extre_module.custom_nn.downsample.gcnet", "ContextGuidedBlock_Down"),
        ("LAWDS", "engine.extre_module.custom_nn.downsample.lawds", "LAWDS"),
    ],
)
def test_parse_module_builds_standard_downsample_modules(module_name, module_path, class_name):
    downsample_module = importlib.import_module(module_path)
    downsample_cls = getattr(downsample_module, class_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=[32],
        ch=[16],
    )

    assert isinstance(module, downsample_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]


def test_parse_module_builds_wavelet_pool_with_four_times_input_channels():
    wavelet_module = importlib.import_module("engine.extre_module.custom_nn.downsample.WaveletPool")
    wavelet_cls = getattr(wavelet_module, "WaveletPool")

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="WaveletPool",
        args=[],
        ch=[16],
    )

    assert isinstance(module, wavelet_cls)
    assert channels == 64
    assert parsed_args == []


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name", "module_params"),
    [
        ("DWR", "engine.extre_module.custom_nn.module.DWR", "DWR", {}),
        ("Faster_Block_CGLU", "engine.extre_module.custom_nn.module.fasterblock", "Faster_Block_CGLU", {"n_div": 4}),
        ("LWGA", "engine.extre_module.custom_nn.module.LWGA", "LWGA", {"stage": 0}),
    ],
)
def test_parse_module_resolves_custom_nn_module_classes_inside_csp_blocks(
    module_name, module_path, class_name, module_params
):
    module_module = importlib.import_module(module_path)
    module_cls = getattr(module_module, class_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="C2f_Block",
        args=[32, {"module": module_name, "param": module_params}, 1],
        ch=[32],
    )

    assert isinstance(module, tasks.C2f_Block)
    assert channels == 32
    assert isinstance(module.m[0], module_cls)
    assert parsed_args[2].func is module_cls


def test_parse_module_recursively_resolves_nested_module_params_inside_csp_blocks():
    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="C2f_Block",
        args=[
            32,
            {
                "module": "ResidualBlock",
                "param": {
                    "module1": {"module": "Conv", "param": {"k": 3, "g": 1}},
                    "module2": {"module": "Conv", "param": {"k": 3, "g": 1}},
                    "attention": {"module": "EMA", "param": {}},
                    "shortcut": True,
                    "e": 0.5,
                },
            },
            1,
        ],
        ch=[32],
    )

    assert isinstance(module, tasks.C2f_Block)
    assert channels == 32
    assert isinstance(module.m[0], tasks.ResidualBlock)
    assert isinstance(module.m[0].cv1, tasks.Conv)
    assert isinstance(module.m[0].cv2, tasks.Conv)
    assert isinstance(module.m[0].attention, tasks.EMA)
    assert parsed_args[2].keywords["module1"].func is tasks.Conv
    assert parsed_args[2].keywords["module2"].func is tasks.Conv
    assert parsed_args[2].keywords["attention"].func is tasks.EMA


def test_mac_fixed_kernels_are_registered_as_module_buffers():
    mac_module = importlib.import_module("engine.extre_module.custom_nn.module.MAC")
    mac_cls = getattr(mac_module, "MAC")

    module = mac_cls(16, 32)

    buffers = dict(module.named_buffers())
    expected_buffers = {"conv1_kernel", "conv2_kernel", "avg_kernel", "edge_kernel"}
    assert expected_buffers.issubset(buffers)
    assert not hasattr(module, "weights")
    assert not hasattr(module, "weights2")
    assert not hasattr(module, "weights3")

    assert torch.equal(module.conv1.conv.weight[:1], buffers["conv1_kernel"])
    assert torch.equal(module.conv2.conv.weight[:1], buffers["conv2_kernel"])
    assert torch.equal(module.conv3[0].weight[:1], buffers["avg_kernel"])
    assert torch.equal(module.conv4[0].weight[:1], buffers["edge_kernel"])


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name"),
    [
        ("CARAFE", "engine.extre_module.custom_nn.upsample.CARAFE", "CARAFE"),
        ("DySample", "engine.extre_module.custom_nn.upsample.DySample", "DySample"),
        ("EUCB", "engine.extre_module.custom_nn.upsample.eucb", "EUCB"),
        ("EUCB_SC", "engine.extre_module.custom_nn.upsample.eucb_sc", "EUCB_SC"),
        ("DOGEUCB", "engine.extre_module.custom_nn.upsample.DOGEUCB", "DOGEUCB"),
        ("FEUCB", "engine.extre_module.custom_nn.upsample.FEUCB", "FEUCB"),
    ],
)
def test_parse_module_builds_channel_preserving_upsample_modules(module_name, module_path, class_name):
    upsample_module = importlib.import_module(module_path)
    upsample_cls = getattr(upsample_module, class_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=[],
        ch=[16],
    )

    assert isinstance(module, upsample_cls)
    assert channels == 16
    assert parsed_args == [16]


def test_parse_module_builds_converse2d_up_with_equal_input_output_channels():
    upsample_module = importlib.import_module("engine.extre_module.custom_nn.upsample.Converse2D_Up")
    upsample_cls = getattr(upsample_module, "Converse2D_Up")

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="Converse2D_Up",
        args=[],
        ch=[16],
    )

    assert isinstance(module, upsample_cls)
    assert channels == 16
    assert parsed_args[:2] == [16, 16]


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name", "expected_args"),
    [
        ("DSUB", "engine.extre_module.custom_nn.upsample.DSUB", "DSUB", [16]),
        ("WaveletUnPool", "engine.extre_module.custom_nn.upsample.WaveletUnPool", "WaveletUnPool", []),
    ],
)
def test_parse_module_builds_channel_reducing_upsample_modules(
    module_name, module_path, class_name, expected_args
):
    upsample_module = importlib.import_module(module_path)
    upsample_cls = getattr(upsample_module, class_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=[],
        ch=[16],
    )

    assert isinstance(module, upsample_cls)
    assert channels == 4
    assert parsed_args == expected_args


def test_parse_module_builds_dynamic_frequency_focus_feature():
    try:
        fdpn_module = importlib.import_module("engine.extre_module.custom_nn.neck.FDPN")
    except ModuleNotFoundError:
        fdpn_module = None

    dynamic_focus_cls = getattr(fdpn_module, "DynamicFrequencyFocusFeature", None) if fdpn_module is not None else None
    assert dynamic_focus_cls is not None, "DynamicFrequencyFocusFeature should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1, 2],
        m="DynamicFrequencyFocusFeature",
        args=[[3, 5, 7, 9]],
        ch=[32, 32, 32],
    )

    assert isinstance(module, dynamic_focus_cls)
    assert channels == 32
    assert parsed_args[0] == [32, 32, 32]
    assert parsed_args[1] == [3, 5, 7, 9]


def test_parse_module_builds_alignment_guided_focus_feature():
    try:
        fdpn_module = importlib.import_module("engine.extre_module.custom_nn.neck.FDPN")
    except ModuleNotFoundError:
        fdpn_module = None

    alignment_focus_cls = getattr(fdpn_module, "AlignmentGuidedFocusFeature", None) if fdpn_module is not None else None
    assert alignment_focus_cls is not None, "AlignmentGuidedFocusFeature should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1, 2],
        m="AlignmentGuidedFocusFeature",
        args=[[3, 5, 7, 9]],
        ch=[32, 32, 32],
    )

    assert isinstance(module, alignment_focus_cls)
    assert channels == 32
    assert parsed_args[0] == [32, 32, 32]
    assert parsed_args[1] == [3, 5, 7, 9]


def test_parse_module_builds_mccg_with_mlp_channel_rules():
    try:
        mccg_module = importlib.import_module("engine.extre_module.custom_nn.mlp.MCCG")
    except ModuleNotFoundError:
        mccg_module = None

    mccg_cls = getattr(mccg_module, "MCCG", None) if mccg_module is not None else None
    assert mccg_cls is not None, "MCCG should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="MCCG",
        args=[24, 48],
        ch=[16],
    )

    assert isinstance(module, mccg_cls)
    assert channels == 24
    assert parsed_args == [16, 48, 24]


def test_parse_module_builds_dsrg_with_mlp_channel_rules():
    try:
        dsrg_module = importlib.import_module("engine.extre_module.custom_nn.mlp.DSRG")
    except ModuleNotFoundError:
        dsrg_module = None

    dsrg_cls = getattr(dsrg_module, "DSRG", None) if dsrg_module is not None else None
    assert dsrg_cls is not None, "DSRG should be implemented before parse_module can build it"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="DSRG",
        args=[24, 48],
        ch=[16],
    )

    assert isinstance(module, dsrg_cls)
    assert channels == 24
    assert parsed_args == [16, 48, 24]


def test_parse_module_builds_polyconv_with_conv_channel_rules(monkeypatch):
    polyconv_module = importlib.import_module("engine.extre_module.custom_nn.conv_module.PolyConv")
    polyconv_cls = getattr(polyconv_module, "PolyConv")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve PolyConv from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="PolyConv",
        args=[32, 1.0],
        ch=[16],
    )

    assert isinstance(module, polyconv_cls)
    assert channels == 32
    assert parsed_args[:2] == [16, 32]
    assert called == {}


def test_parse_module_builds_polymlp_with_mlp_channel_rules(monkeypatch):
    polymlp_module = importlib.import_module("engine.extre_module.custom_nn.mlp.PolyMLP")
    polymlp_cls = getattr(polymlp_module, "PolyMLP")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve PolyMLP from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="PolyMLP",
        args=[24, 48],
        ch=[16],
    )

    assert isinstance(module, polymlp_cls)
    assert channels == 24
    assert parsed_args == [16, 48, 24]
    assert called == {}


def test_parse_module_builds_saa_with_transformer_channel_rules(monkeypatch):
    saa_module = importlib.import_module("engine.extre_module.custom_nn.transformer.SAA")
    saa_cls = getattr(saa_module, "SAA")
    called = {}

    def _fake_create_model(name, pretrained, features_only):
        called["name"] = name
        called["pretrained"] = pretrained
        called["features_only"] = features_only
        raise AssertionError("parse_module should resolve SAA from local imports, not timm")

    monkeypatch.setattr(tasks.timm, "create_model", _fake_create_model)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="SAA",
        args=[],
        ch=[32],
    )

    assert isinstance(module, saa_cls)
    assert channels == 32
    assert parsed_args == [32]
    assert called == {}


def test_parse_module_builds_msam_with_transformer_channel_rules(monkeypatch):
    msam_module = importlib.import_module("engine.extre_module.custom_nn.transformer.MSAM")
    msam_cls = getattr(msam_module, "MSAM")

    monkeypatch.setattr(
        tasks.timm,
        "create_model",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("parse_module should resolve MSAM from local imports, not timm")
        ),
    )

    module, channels, _, parsed_args = tasks.parse_module(
        d={}, i=0, f=0, m="MSAM", args=[], ch=[32]
    )

    assert isinstance(module, msam_cls)
    assert channels == 32
    assert parsed_args == [32]


def test_parse_module_builds_a3fpn_tri_with_multi_input_channel_rules():
    try:
        a3fpn_module = importlib.import_module("engine.extre_module.custom_nn.neck_module.A3FPN")
    except ModuleNotFoundError:
        a3fpn_module = None

    a3fpn_tri_cls = getattr(a3fpn_module, "A3FPNTri", None) if a3fpn_module is not None else None
    assert a3fpn_tri_cls is not None, "A3FPNTri should be implemented under custom_nn/neck_module/A3FPN.py"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1, 2],
        m="A3FPNTri",
        args=[32],
        ch=[32, 32, 32],
    )

    assert isinstance(module, a3fpn_tri_cls)
    assert channels == [32, 32, 32]
    assert parsed_args[0] == [32, 32, 32]
    assert parsed_args[1] == 32


def test_parse_module_builds_a3fusion2_with_multi_input_channel_rules():
    try:
        a3fpn_module = importlib.import_module("engine.extre_module.custom_nn.neck_module.A3FPN")
    except ModuleNotFoundError:
        a3fpn_module = None

    a3fusion2_cls = getattr(a3fpn_module, "A3Fusion2", None) if a3fpn_module is not None else None
    assert a3fusion2_cls is not None, "A3Fusion2 should be implemented under custom_nn/neck_module/A3FPN.py"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1],
        m="A3Fusion2",
        args=[0],
        ch=[32, 64],
    )

    assert isinstance(module, a3fusion2_cls)
    assert channels == 32
    assert parsed_args[0] == 0
    assert parsed_args[1] == [32, 64]


def test_parse_module_builds_a3fusion3_with_multi_input_channel_rules():
    try:
        a3fpn_module = importlib.import_module("engine.extre_module.custom_nn.neck_module.A3FPN")
    except ModuleNotFoundError:
        a3fpn_module = None

    a3fusion3_cls = getattr(a3fpn_module, "A3Fusion3", None) if a3fpn_module is not None else None
    assert a3fusion3_cls is not None, "A3Fusion3 should be implemented under custom_nn/neck_module/A3FPN.py"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=[0, 1, 2],
        m="A3Fusion3",
        args=[2],
        ch=[32, 32, 64],
    )

    assert isinstance(module, a3fusion3_cls)
    assert channels == 64
    assert parsed_args[0] == 2
    assert parsed_args[1] == [32, 32, 64]


def test_parse_module_builds_a3conv_with_single_input_channel_rules():
    try:
        a3fpn_module = importlib.import_module("engine.extre_module.custom_nn.neck_module.A3FPN")
    except ModuleNotFoundError:
        a3fpn_module = None

    a3conv_cls = getattr(a3fpn_module, "A3Conv", None) if a3fpn_module is not None else None
    assert a3conv_cls is not None, "A3Conv should be implemented under custom_nn/neck_module/A3FPN.py"

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="A3Conv",
        args=[24, 3, 1, 1],
        ch=[16],
    )

    assert isinstance(module, a3conv_cls)
    assert channels == 24
    assert parsed_args[:5] == [16, 24, 3, 1, 1]


@pytest.mark.parametrize(
    ("module_name", "module_path", "class_name"),
    [
        ("ACAB", "engine.extre_module.custom_nn.attention.ACAB", "ACAB"),
        ("CASAB", "engine.extre_module.custom_nn.attention.CASAB", "CASAB"),
        ("ContrastDrivenFeatureAggregation", "engine.extre_module.custom_nn.attention.CDFA", "ContrastDrivenFeatureAggregation"),
        ("CoordAtt", "engine.extre_module.custom_nn.attention.ca", "CoordAtt"),
        ("DeformableLKA", "engine.extre_module.custom_nn.attention.DeformableLKA", "DeformableLKA"),
        ("DHPF", "engine.extre_module.custom_nn.attention.DHPF", "DHPF"),
        ("EMA", "engine.extre_module.custom_nn.attention.ema", "EMA"),
        ("FSDA", "engine.extre_module.custom_nn.attention.FSDA", "FSDA"),
        ("KSFA", "engine.extre_module.custom_nn.attention.KSFA", "KSFA"),
        ("LSKBlock", "engine.extre_module.custom_nn.attention.lsk", "LSKBlock"),
        ("MCA", "engine.extre_module.custom_nn.attention.MCA", "MCA"),
        ("MLCA", "engine.extre_module.custom_nn.attention.mlca", "MLCA"),
        ("MultiSEAM", "engine.extre_module.custom_nn.attention.MultiSEAM", "MultiSEAM"),
        ("SimAM", "engine.extre_module.custom_nn.attention.simam", "SimAM"),
    ],
)
def test_parse_module_builds_channel_preserving_attention_modules(module_name, module_path, class_name):
    attention_module = importlib.import_module(module_path)
    attention_cls = getattr(attention_module, class_name)

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m=module_name,
        args=[],
        ch=[32],
    )

    assert isinstance(module, attention_cls)
    assert channels == 32
    assert parsed_args == [32]


def test_parse_module_builds_aca_with_input_and_output_channels():
    attention_module = importlib.import_module("engine.extre_module.custom_nn.attention.ACA")
    aca_cls = getattr(attention_module, "ACA")

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="ACA",
        args=[0.5],
        ch=[32],
    )

    assert isinstance(module, aca_cls)
    assert channels == 32
    assert parsed_args == [32, 0.5]


def test_parse_module_builds_fsa_with_channel_and_spatial_size():
    attention_module = importlib.import_module("engine.extre_module.custom_nn.attention.FSA")
    fsa_cls = getattr(attention_module, "FSA")

    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="FSA",
        args=[[20, 20], 10],
        ch=[32],
    )

    assert isinstance(module, fsa_cls)
    assert channels == 32
    assert parsed_args == [32, [20, 20], 10]


def test_parse_module_resolves_metaformer_transformer_mlp_and_norm_from_yaml_dicts():
    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="MetaFormer_Block",
        args=[
            32,
            {"module": "MSLA", "param": {"num_heads": 4}},
            {"module": "DFFN", "param": {"drop": 0.0}},
            {"module": "DynamicERF", "param": {"channels_last": False}},
            {"selfatt": True},
        ],
        ch=[32],
    )

    assert isinstance(module, tasks.MetaFormer_Block)
    assert channels == 32
    assert isinstance(module.token_mixer, tasks.MSLA)
    assert isinstance(module.mlp, tasks.DFFN)
    assert isinstance(module.norm1, tasks.DynamicERF)
    assert parsed_args[0][2].func is tasks.MSLA
    assert parsed_args[0][3].func is tasks.DFFN
    assert parsed_args[0][4].func is tasks.DynamicERF
    assert parsed_args[1] == {"selfatt": True}


def test_tasks_exports_mamba_modules_for_direct_yaml_resolution():
    expected_names = {
        "MambaSS2D",
        "ASSM",
        "SAVSS",
        "MobileMambaModule",
        "VMM",
        "GL_VSS",
        "VMAMBA2Block",
        "TViMBlock",
        "CSI",
        "SFMB",
        "GLSS",
        "GLSS2D",
        "TransMixerModule",
        "SparseStateSpace",
        "GradMamba",
        "PatchMamba",
    }

    missing_names = [name for name in sorted(expected_names) if not hasattr(tasks, name)]

    assert missing_names == []


def test_parse_module_builds_mamba_module_with_channel_preserving_rule():
    module, channels, _, parsed_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="MambaSS2D",
        args=[8, 1.0],
        ch=[32],
    )

    assert isinstance(module, tasks.MambaSS2D)
    assert channels == 32
    assert parsed_args[:3] == [32, 8, 1.0]


def test_parse_module_builds_direct_transformer_mlp_and_norm_layers():
    transformer, transformer_channels, _, transformer_args = tasks.parse_module(
        d={},
        i=0,
        f=0,
        m="SHSA",
        args=[],
        ch=[32],
    )
    mlp, mlp_channels, _, mlp_args = tasks.parse_module(
        d={},
        i=1,
        f=0,
        m="DFFN",
        args=[48, 64],
        ch=[32],
    )
    norm, norm_channels, _, norm_args = tasks.parse_module(
        d={},
        i=2,
        f=0,
        m="DynamicERF",
        args=[],
        ch=[32],
    )

    assert isinstance(transformer, tasks.SHSA)
    assert transformer_channels == 32
    assert transformer_args == [32]
    assert isinstance(mlp, tasks.DFFN)
    assert mlp_channels == 48
    assert mlp_args == [32, 64, 48]
    assert isinstance(norm, tasks.DynamicERF)
    assert norm_channels == 32
    assert norm_args == [32]


class _DummyBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = _FeatureLayer()

    def forward(self, x):
        return x


class _FeatureLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = -1
        self.i = 0

    def forward(self, x):
        return x


class _IdentityEncoder(nn.Module):
    def forward(self, x):
        return x


class _RecordingDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = [0]
        self.last_text_feats = None
        self.last_targets = None

    def forward(self, feats, targets=None, text_feats=None):
        self.last_text_feats = text_feats
        self.last_targets = targets
        return {"pred_logits": torch.zeros(feats[0].shape[0], 2, 3), "pred_boxes": torch.zeros(feats[0].shape[0], 2, 4)}


def test_ovdeim_mg_uses_text_cache_and_text_adapter(tmp_path, monkeypatch):
    cache_path = tmp_path / "text_cache.pth"
    torch.save(
        {
            "text_feats": torch.randn(3, 16),
            "prompts": ["a photo of a cat", "a photo of a dog", "a photo of a bird"],
            "categories": ["cat", "dog", "bird"],
            "prompt_template": "a photo of a {}",
        },
        cache_path,
    )

    def _fake_yaml_load(_):
        return {"backbone": [], "encoder": [], "decoder": []}

    def _fake_parse_model(d, ch, nc, eval_spatial_size, verbose=True):
        return _DummyBackbone(), _IdentityEncoder(), _RecordingDecoder(), [0], {
            "feat_channels": [3],
            "feat_strides": [8],
        }

    monkeypatch.setattr(tasks, "yaml_load", _fake_yaml_load)
    monkeypatch.setattr(tasks, "parse_model", _fake_parse_model)

    model = tasks.OVDEIM_MG(
        yaml_path="dummy.yml",
        img_dim=8,
        text_dim=16,
        text_adapter_layers=1,
        text_cache_file=str(cache_path),
    )

    outputs = model(torch.randn(2, 3, 8, 8))

    assert outputs["pred_logits"].shape == (2, 2, 3)
    assert model.decoder.last_text_feats.shape == (2, 3, 8)
    assert model.text_prompts == ["a photo of a cat", "a photo of a dog", "a photo of a bird"]
