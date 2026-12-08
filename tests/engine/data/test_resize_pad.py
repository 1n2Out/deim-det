import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data._misc import convert_to_tv_tensor
from engine.data.transforms import ResizePad


def _rgb_image(width: int, height: int, value: int = 255) -> Image.Image:
    array = np.full((height, width, 3), value, dtype=np.uint8)
    return Image.fromarray(array)


def test_resize_pad_center_keeps_ratio_and_centers_padding():
    image = _rgb_image(width=8, height=4)
    target = {
        "boxes": convert_to_tv_tensor(
            torch.tensor([[2.0, 1.0, 6.0, 3.0]], dtype=torch.float32),
            key="boxes",
            spatial_size=(4, 8),
        )
    }

    out_image, out_target = ResizePad(size=[8, 8], pad_mode="center")(image, target)

    assert out_image.size == (8, 8)
    assert torch.equal(out_target["padding"], torch.tensor([0, 2, 0, 2]))
    assert torch.allclose(
        out_target["boxes"].as_subclass(torch.Tensor),
        torch.tensor([[2.0, 3.0, 6.0, 5.0]], dtype=torch.float32),
    )


def test_resize_pad_random_offsets_padding(monkeypatch):
    image = _rgb_image(width=4, height=8)
    target = {
        "boxes": convert_to_tv_tensor(
            torch.tensor([[1.0, 2.0, 3.0, 6.0]], dtype=torch.float32),
            key="boxes",
            spatial_size=(8, 4),
        )
    }

    monkeypatch.setattr(
        "engine.data.transforms._transforms.torch.randint",
        lambda low, high, size: torch.tensor([1]),
    )

    out_image, out_target = ResizePad(size=[8, 8], pad_mode="random")(image, target)

    assert out_image.size == (8, 8)
    assert torch.equal(out_target["padding"], torch.tensor([1, 0, 3, 0]))
    assert torch.allclose(
        out_target["boxes"].as_subclass(torch.Tensor),
        torch.tensor([[2.0, 2.0, 4.0, 6.0]], dtype=torch.float32),
    )
