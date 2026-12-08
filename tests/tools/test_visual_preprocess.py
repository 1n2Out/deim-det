import copy
import importlib
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.core import YAMLConfig


def _write_rgb(path: Path, size=(17, 13)):
    image = Image.new("RGB", size, color=(128, 64, 32))
    image.save(path)
    return path


def _load_heatmap_module(monkeypatch):
    fake_grad_cam = types.ModuleType("pytorch_grad_cam")

    class _FakeCam:
        def __init__(self, *args, **kwargs):
            pass

    for name in (
        "GradCAMPlusPlus",
        "GradCAM",
        "XGradCAM",
        "EigenCAM",
        "HiResCAM",
        "LayerCAM",
        "RandomCAM",
        "EigenGradCAM",
    ):
        setattr(fake_grad_cam, name, _FakeCam)

    fake_utils = types.ModuleType("pytorch_grad_cam.utils.image")
    fake_utils.show_cam_on_image = lambda image, cam: image
    fake_utils.scale_cam_image = lambda image: image

    fake_ag = types.ModuleType("pytorch_grad_cam.activations_and_gradients")
    fake_ag.ActivationsAndGradients = object

    monkeypatch.setitem(sys.modules, "pytorch_grad_cam", fake_grad_cam)
    monkeypatch.setitem(sys.modules, "pytorch_grad_cam.utils.image", fake_utils)
    monkeypatch.setitem(sys.modules, "pytorch_grad_cam.activations_and_gradients", fake_ag)
    sys.modules.pop("heatmap", None)

    return importlib.import_module("heatmap")


def test_transform_config_lookup_supports_dataset_and_fallback_shapes():
    from tools.visualization.val_preprocess import get_val_transform_cfg

    dataset_shape = types.SimpleNamespace(
        yaml_cfg={"val_dataloader": {"dataset": {"transforms": {"type": "Compose", "ops": []}}}}
    )
    fallback_shape = types.SimpleNamespace(
        yaml_cfg={"val_dataloader": {"transforms": {"type": "Compose", "ops": []}}}
    )

    assert get_val_transform_cfg(dataset_shape)["type"] == "Compose"
    assert get_val_transform_cfg(fallback_shape)["type"] == "Compose"


def test_build_transform_from_cfg_does_not_mutate_config():
    from tools.visualization.val_preprocess import build_transform_from_cfg

    transform_cfg = {"type": "Compose", "ops": [{"type": "Resize", "size": [32, 32]}]}
    original = copy.deepcopy(transform_cfg)

    transform = build_transform_from_cfg(transform_cfg)

    assert transform.__class__.__name__ == "Compose"
    assert transform_cfg == original


def test_single_modal_prepare_visual_input_uses_yaml_size(tmp_path):
    from tools.visualization.val_preprocess import prepare_visual_input

    image_path = _write_rgb(tmp_path / "frame.jpg")
    cfg = YAMLConfig("tools/tests/dfine.yml")

    bundle = prepare_visual_input(cfg, image_path, device=torch.device("cpu"))

    assert torch.is_tensor(bundle.samples)
    assert bundle.samples.shape == (1, 3, 640, 640)
    assert bundle.model_input is bundle.samples
    assert bundle.orig_size.tolist() == [[17, 13]]
    assert bundle.box_format == "xyxy"
    assert not bundle.is_multimodal
    assert not bundle.is_obb
    assert not bundle.is_seg


def test_multimodal_prepare_visual_input_batches_rgb_and_npy(tmp_path):
    from tools.visualization.val_preprocess import prepare_visual_input

    image_path = _write_rgb(tmp_path / "frame.jpg", size=(11, 7))
    npy_path = tmp_path / "frame.npy"
    np.save(npy_path, np.arange(77, dtype=np.float32).reshape(7, 11))
    cfg = YAMLConfig("tools/tests/dfine-mm-ov.yml")

    bundle = prepare_visual_input(cfg, image_path, device=torch.device("cpu"), modality_path=npy_path)

    assert set(bundle.samples) == {"rgb", "npy"}
    assert bundle.samples["rgb"].shape == (1, 3, 640, 640)
    assert bundle.samples["npy"].shape == (1, 1, 640, 640)
    assert bundle.model_input is bundle.samples
    assert bundle.samples["npy"].min().item() == pytest.approx(0.0)
    assert bundle.samples["npy"].max().item() == pytest.approx(76.0 / 255.0)
    assert bundle.is_multimodal


def test_obb_prepare_visual_input_uses_normalize_and_xywhr_metadata(tmp_path):
    from tools.visualization.val_preprocess import prepare_visual_input

    image_path = _write_rgb(tmp_path / "frame.jpg")
    cfg = YAMLConfig("tools/tests/dfine-obb.yml")

    bundle = prepare_visual_input(cfg, image_path, device=torch.device("cpu"))

    assert bundle.samples.shape == (1, 3, 640, 640)
    assert bundle.samples.min().item() < 0.0
    assert bundle.box_format == "xywhr"
    assert bundle.is_obb


def test_resize_pad_metadata_is_returned_when_padding_is_present(tmp_path):
    from tools.visualization.val_preprocess import prepare_visual_input

    image_path = _write_rgb(tmp_path / "frame.jpg", size=(10, 6))
    cfg = types.SimpleNamespace(
        yaml_cfg={
            "val_dataloader": {
                "dataset": {
                    "transforms": {
                        "type": "Compose",
                        "ops": [
                            {"type": "ResizePad", "size": [16, 16]},
                            {"type": "ConvertPILImage", "dtype": "float32", "scale": True},
                        ],
                    }
                }
            }
        }
    )

    bundle = prepare_visual_input(cfg, image_path, device=torch.device("cpu"))

    assert bundle.samples.shape == (1, 3, 16, 16)
    assert bundle.resize_pad is not None
    assert bundle.resize_pad["padding"].shape == (1, 4)
    assert bundle.resize_pad["size"].tolist() == [[16.0, 16.0]]


def test_seg_config_detection_from_postprocessor_and_evaluator():
    from tools.visualization.val_preprocess import is_seg_cfg

    assert is_seg_cfg(YAMLConfig("tools/tests/dfine-seg.yml"))
    assert not is_seg_cfg(YAMLConfig("tools/tests/dfine.yml"))


def test_heatmap_postprocessor_unpack_accepts_seg_and_obb_draw_metadata(monkeypatch):
    heatmap = _load_heatmap_module(monkeypatch)
    labels = torch.zeros((1, 2), dtype=torch.long)
    boxes = torch.zeros((1, 2, 4))
    scores = torch.ones((1, 2))
    masks = [torch.zeros((2, 8, 8), dtype=torch.bool)]

    unpacked = heatmap.unpack_postprocessor_outputs((labels, boxes, scores, masks))

    assert unpacked == (labels, boxes, scores, masks)
    assert heatmap.get_draw_kwargs(is_seg=True, is_obb=False, masks=masks) == {
        "masks": masks,
        "box_format": "xyxy",
    }
    assert heatmap.get_draw_kwargs(is_seg=False, is_obb=True, masks=None) == {
        "box_format": "xywhr",
    }


def test_heatmap_target_returns_tensor_when_threshold_filters_everything(monkeypatch):
    heatmap = _load_heatmap_module(monkeypatch)
    target = heatmap.deim_target("class", conf=1.0, ratio=1.0)
    logits = torch.tensor([[-2.0, -1.0]], requires_grad=True)
    boxes = torch.zeros((1, 4), requires_grad=True)

    loss = target((logits, boxes))

    assert torch.is_tensor(loss)
    assert loss.requires_grad
    loss.backward()
