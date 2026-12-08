import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import engine
from engine.core.workspace import GLOBAL_CONFIG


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


def test_engine_registers_ovdeim_components():
    expected = {
        "OVDEIM",
        "OVDEIM_MG",
        "OVDFINETransformer",
        "OVDFINESegTransformer",
        "OVDEIMV2Transformer",
    }
    missing = expected.difference(GLOBAL_CONFIG.keys())
    assert not missing, f"Missing OV-DEIM registrations: {sorted(missing)}"
    assert "OVDEIMTransformer" not in GLOBAL_CONFIG


def test_batch_image_collate_keeps_targets_unmodified():
    collate = engine.data.BatchImageCollateFunction()
    collate.set_epoch(0)

    samples, targets = collate([_make_item(0.2), _make_item(0.8)])

    assert samples.shape == (2, 3, 8, 8)
    assert len(targets) == 2
    for target in targets:
        assert "text_feats" not in target
