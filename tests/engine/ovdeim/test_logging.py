import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine
from engine.data.dataset.coco_dataset import CocoDetection
from engine.ovdeim.ovdeim import OVDEIM


def _make_item(value: float, *, h: int = 8, w: int = 8):
    sample = torch.full((3, h, w), value, dtype=torch.float32)
    target = {
        "boxes": torch.tensor([[0.5, 0.5, 0.5, 0.5]], dtype=torch.float32),
        "labels": torch.tensor([1], dtype=torch.int64),
        "area": torch.tensor([200.0], dtype=torch.float32),
        "iscrowd": torch.tensor([0], dtype=torch.int64),
        "image_id": torch.tensor([0], dtype=torch.int64),
        "orig_size": torch.tensor([h, w], dtype=torch.int64),
        "size": torch.tensor([h, w], dtype=torch.int64),
    }
    return sample, target


class _DummyBackbone(torch.nn.Module):
    def forward(self, x):
        return [x, torch.nn.functional.avg_pool2d(x, kernel_size=2)]


class _IdentityEncoder(torch.nn.Module):
    def forward(self, x):
        return x


class _RecordingDecoder(torch.nn.Module):
    def forward(self, feats, targets=None, text_feats=None):
        return {"pred_logits": torch.zeros(feats[0].shape[0], 2, 3), "pred_boxes": torch.zeros(feats[0].shape[0], 2, 4)}


def test_ovdeim_logs_cache_and_first_forward_once(tmp_path, monkeypatch):
    import engine.ovdeim.ovdeim as ovdeim_mod

    messages = []
    monkeypatch.setattr(ovdeim_mod.logger, "info", lambda msg: messages.append(str(msg)))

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

    model = OVDEIM(
        backbone=_DummyBackbone(),
        encoder=_IdentityEncoder(),
        decoder=_RecordingDecoder(),
        img_dim=8,
        text_dim=16,
        text_adapter_layers=1,
        text_cache_file=str(cache_path),
    )

    inputs = torch.randn(2, 8, 8, 8)
    model(inputs)
    model(inputs)

    loaded_logs = [m for m in messages if "OV text cache loaded for model" in m]
    first_use_logs = [m for m in messages if "OV model text features" in m]
    assert len(loaded_logs) == 1
    assert len(first_use_logs) == 1
    assert any("prompt_template=a photo of a {}" in m for m in loaded_logs)
    assert any("prompts=['a photo of a cat', 'a photo of a dog', 'a photo of a bird']" in m for m in loaded_logs)


def test_coco_detection_does_not_require_ov_text_cache(tmp_path):
    img_dir = tmp_path / "images"
    img_dir.mkdir()
    Image.new("RGB", (8, 8), color=(0, 0, 0)).save(img_dir / "img1.jpg")

    ann_path = tmp_path / "ann.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": "img1.jpg", "width": 8, "height": 8}],
                "annotations": [],
                "categories": [{"id": 1, "name": "car"}],
            }
        )
    )

    dataset = CocoDetection(
        img_folder=str(img_dir),
        ann_file=str(ann_path),
        transforms=None,
        return_masks=False,
        num_classes=2,
    )
    assert len(dataset) == 1
