import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data.dataloader import BatchImageCollateFunction, BatchMultimodalCollateFunction
from engine.data.transforms import ConvertPILImage, NormalizeNPYMinMax
from engine.data.transforms.multimodal_obb_container import MultimodalOBBCompose


def _make_obb_item(value: float, *, h=8, w=8):
    sample = {
        "rgb": torch.full((3, h, w), value, dtype=torch.float32),
        "npy": torch.full((1, h, w), value, dtype=torch.float32),
    }
    target = {
        "boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5, 0.0]], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.int64),
        "area": torch.tensor([200.0], dtype=torch.float32),
        "obb_polygons": torch.tensor([[1.0, 1.0, 4.0, 1.0, 4.0, 4.0, 1.0, 4.0]], dtype=torch.float32),
        "image_id": torch.tensor([0], dtype=torch.int64),
        "orig_size": torch.tensor([w, h], dtype=torch.int64),
    }
    return sample, target


def test_batch_multimodal_collate_keeps_obb_targets_without_mixup():
    collate = BatchMultimodalCollateFunction(base_size=640, base_size_repeat=None, mixup_prob=0.0)

    samples, targets = collate([_make_obb_item(0.2), _make_obb_item(0.8)])

    assert samples["rgb"].shape[0] == 2
    assert samples["npy"].shape[0] == 2
    assert targets[0]["boxes"].shape[-1] == 5
    assert "obb_polygons" in targets[0]


def test_batch_multimodal_collate_stacks_obb_after_image_modality_normalize():
    compose = MultimodalOBBCompose(
        ops=[
            ConvertPILImage(dtype="float32", scale=True),
            NormalizeNPYMinMax(),
        ]
    )
    collate = BatchMultimodalCollateFunction(base_size=640, base_size_repeat=None, mixup_prob=0.0)

    items = []
    for idx, value in enumerate((32, 128)):
        base = np.full((8, 8), value, dtype=np.uint8)
        sample = {
            "rgb": Image.fromarray(np.stack([base, base, base], axis=-1)),
            "npy": Image.fromarray(base, mode="L"),
        }
        target = _make_obb_item(float(idx), h=8, w=8)[1]
        out_sample, out_target, _ = compose(sample, target, object())
        items.append((out_sample, out_target))

    samples, targets = collate(items)

    assert samples["rgb"].shape == (2, 3, 8, 8)
    assert samples["npy"].shape == (2, 1, 8, 8)
    assert samples["npy"].dtype == torch.float32
    assert targets[0]["boxes"].shape[-1] == 5
    assert "obb_polygons" in targets[0]


def test_batch_multimodal_collate_supports_obb_mixup(monkeypatch):
    collate = BatchMultimodalCollateFunction(mixup_prob=1.0, mixup_epochs=[0, 10], copyblend_prob=0.0)
    collate.set_epoch(0)

    monkeypatch.setattr("engine.data.dataloader.random.random", lambda: 0.0)
    monkeypatch.setattr("engine.data.dataloader.random.uniform", lambda a, b: 0.5)

    samples, targets = collate([_make_obb_item(0.2), _make_obb_item(0.8)])

    assert torch.allclose(samples["rgb"][0], torch.full((3, 8, 8), 0.5))
    assert torch.allclose(samples["npy"][0], torch.full((1, 8, 8), 0.5))
    assert targets[0]["boxes"].shape == (2, 5)
    assert targets[0]["obb_polygons"].shape == (2, 8)
    assert targets[0]["labels"].shape == (2,)
    assert targets[0]["area"].shape == (2,)
    assert targets[0]["mixup"].tolist() == [0.5, 0.5]


def test_batch_multimodal_collate_supports_obb_copyblend(monkeypatch):
    collate = BatchMultimodalCollateFunction(
        mixup_prob=0.0,
        copyblend_prob=1.0,
        copyblend_epochs=[0, 10],
        copyblend_type="copy",
        area_threshold=0,
        num_objects=1,
    )
    collate.set_epoch(0)

    monkeypatch.setattr("engine.data.dataloader.random.random", lambda: 0.0)
    monkeypatch.setattr("engine.data.dataloader.random.randint", lambda a, b: a)
    monkeypatch.setattr("engine.data.dataloader.random.sample", lambda seq, k: [seq[0]])
    monkeypatch.setattr("engine.data.dataloader.random.uniform", lambda a, b: 0.5)

    samples, targets = collate([_make_obb_item(0.2), _make_obb_item(0.8)])

    assert samples["rgb"].shape == (2, 3, 8, 8)
    assert samples["npy"].shape == (2, 1, 8, 8)
    assert targets[0]["boxes"].shape == (2, 5)
    assert targets[0]["obb_polygons"].shape == (2, 8)
    assert torch.isfinite(targets[0]["boxes"]).all()
    assert torch.isfinite(targets[0]["obb_polygons"]).all()
    assert targets[0]["mixup"].tolist() == [1.0, 0.5]


def test_batch_image_collate_supports_obb_mixup(monkeypatch):
    collate = BatchImageCollateFunction(mixup_prob=1.0, mixup_epochs=[0, 10], copyblend_prob=0.0)
    collate.set_epoch(0)

    monkeypatch.setattr("engine.data.dataloader.random.random", lambda: 0.0)
    monkeypatch.setattr("engine.data.dataloader.random.uniform", lambda a, b: 0.5)

    items = [(sample["rgb"], target) for sample, target in [_make_obb_item(0.2), _make_obb_item(0.8)]]
    samples, targets = collate(items)

    assert torch.allclose(samples[0], torch.full((3, 8, 8), 0.5))
    assert targets[0]["boxes"].shape == (2, 5)
    assert targets[0]["obb_polygons"].shape == (2, 8)
    assert targets[0]["labels"].shape == (2,)
    assert targets[0]["area"].shape == (2,)
    assert targets[0]["mixup"].tolist() == [0.5, 0.5]


def test_batch_image_collate_supports_obb_copyblend(monkeypatch):
    collate = BatchImageCollateFunction(
        mixup_prob=0.0,
        copyblend_prob=1.0,
        copyblend_epochs=[0, 10],
        copyblend_type="copy",
        area_threshold=0,
        num_objects=1,
    )
    collate.set_epoch(0)

    monkeypatch.setattr("engine.data.dataloader.random.random", lambda: 0.0)
    monkeypatch.setattr("engine.data.dataloader.random.randint", lambda a, b: a)
    monkeypatch.setattr("engine.data.dataloader.random.sample", lambda seq, k: [seq[0]])
    monkeypatch.setattr("engine.data.dataloader.random.uniform", lambda a, b: 0.5)

    items = [(sample["rgb"], target) for sample, target in [_make_obb_item(0.2), _make_obb_item(0.8)]]
    samples, targets = collate(items)

    assert samples.shape == (2, 3, 8, 8)
    assert targets[0]["boxes"].shape == (2, 5)
    assert targets[0]["obb_polygons"].shape == (2, 8)
    assert torch.isfinite(targets[0]["boxes"]).all()
    assert torch.isfinite(targets[0]["obb_polygons"]).all()
