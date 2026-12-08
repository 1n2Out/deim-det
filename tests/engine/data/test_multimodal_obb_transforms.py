import math
import sys
from pathlib import Path

import pytest
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data.transforms import ConvertOBBBoxes, ConvertPILImage, LookupTextFeats, NormalizeNPYMinMax, OBBResize, RandomLoadTexts
from engine.data.transforms.multimodal_obb_container import MultimodalOBBCompose
from engine.data.transforms.multimodal_obb_mosaic import MultimodalOBBMosaic


class _FakeDataset:
    epoch = 0

    def __init__(self, items):
        self.items = items
        self.category2name = {0: "car", 1: "truck"}
        self.label2category = {0: 0, 1: 1}
        self.detect_text_list = ["car", "truck"]
        self.text_cache = {
            "car": torch.tensor([1.0, 0.0]),
            "truck": torch.tensor([0.0, 1.0]),
        }

    def __len__(self):
        return len(self.items)

    def load_item(self, idx):
        sample, target = self.items[idx]
        return {"rgb": sample["rgb"].copy(), "npy": sample["npy"].copy()}, {
            key: value.clone() if hasattr(value, "clone") else value for key, value in target.items()
        }


class AssertOBBNpyIsPIL(NormalizeNPYMinMax):
    def forward(self, *inputs):
        inputs = inputs if len(inputs) > 1 else inputs[0]
        sample, target, dataset = inputs
        assert torch.is_tensor(sample["rgb"])
        assert isinstance(sample["npy"], Image.Image)
        return super().forward(sample, target, dataset)


def make_multimodal_obb_sample(width=100, height=80, value=0):
    sample = {
        "rgb": Image.new("RGB", (width, height), color=(value, value, value)),
        "npy": Image.new("L", (width, height), color=value),
    }
    target = {
        "image_id": torch.tensor([value], dtype=torch.int64),
        "idx": torch.tensor([value], dtype=torch.int64),
        "labels": torch.tensor([1], dtype=torch.int64),
        "obb_polygons": torch.tensor(
            [[10.0, 20.0, 50.0, 20.0, 50.0, 40.0, 10.0, 40.0]],
            dtype=torch.float32,
        ),
        "area": torch.tensor([800.0], dtype=torch.float32),
        "orig_size": torch.tensor([width, height], dtype=torch.int64),
        "size": torch.tensor([width, height], dtype=torch.int64),
    }
    return sample, target


def test_multimodal_obb_compose_convert_pil_image_only_converts_rgb():
    sample, target = make_multimodal_obb_sample(width=100, height=80, value=64)
    dataset = _FakeDataset([(sample, target)])
    transform = MultimodalOBBCompose(
        ops=[
            OBBResize(size=[100, 80]),
            ConvertPILImage(dtype="float32", scale=True),
            AssertOBBNpyIsPIL(),
        ]
    )

    sample, _, _ = transform(sample, target, dataset)

    assert torch.is_tensor(sample["npy"])


def test_multimodal_obb_resize_updates_both_modalities_and_polygons():
    sample, target = make_multimodal_obb_sample(width=100, height=80)
    dataset = _FakeDataset([(sample, target)])
    transform = MultimodalOBBCompose(
        ops=[
            OBBResize(size=[640, 640]),
            ConvertPILImage(dtype="float32", scale=True),
            NormalizeNPYMinMax(),
            ConvertOBBBoxes(normalize=True, angle_factor=math.pi),
        ]
    )

    sample, target, _ = transform(sample, target, dataset)

    assert sample["rgb"].shape[-2:] == (640, 640)
    assert sample["npy"].shape[-2:] == (640, 640)
    assert target["boxes"].shape[-1] == 5


def test_multimodal_obb_compose_applies_open_vocab_text_transforms_once():
    sample, target = make_multimodal_obb_sample(width=100, height=80)
    dataset = _FakeDataset([(sample, target)])
    transform = MultimodalOBBCompose(
        ops=[
            OBBResize(size=[640, 640]),
            ConvertPILImage(dtype="float32", scale=True),
            NormalizeNPYMinMax(),
            ConvertOBBBoxes(normalize=True, angle_factor=math.pi),
            RandomLoadTexts(num_classes=2),
            LookupTextFeats(),
        ]
    )

    sample, target, _ = transform(sample, target, dataset)

    assert sample["rgb"].shape[-2:] == (640, 640)
    assert sample["npy"].shape[-2:] == (640, 640)
    assert target["texts"] == ["truck", "car"]
    assert target["text_feats"].shape == (2, 2)


def test_random_load_texts_raises_for_unknown_label():
    sample, target = make_multimodal_obb_sample(width=100, height=80)
    target["labels"] = torch.tensor([1, 2], dtype=torch.int64)
    target["obb_polygons"] = torch.cat([target["obb_polygons"], target["obb_polygons"] + 10.0], dim=0)
    target["area"] = torch.tensor([800.0, 800.0], dtype=torch.float32)
    dataset = _FakeDataset([(sample, target)])

    with pytest.raises(ValueError, match="RandomLoadTexts cannot map labels"):
        RandomLoadTexts(num_classes=2)((sample, target, dataset))


def test_multimodal_obb_mosaic_merges_rgb_npy_and_obb_polygons():
    items = [make_multimodal_obb_sample(value=i) for i in range(4)]
    dataset = _FakeDataset(items)
    sample, target = items[0]
    transform = MultimodalOBBMosaic(output_size=[80, 100], probability=1.0, use_cache=False)

    sample, target, _ = transform(sample, target, dataset)

    assert sample["rgb"].size == sample["npy"].size
    assert target["obb_polygons"].ndim == 2
    assert target["obb_polygons"].shape[-1] == 8
    assert target["labels"].numel() == 4
