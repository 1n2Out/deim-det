import torch
from PIL import Image

from tools.inference.obb.torch_inf import (
    DEFAULT_DOTA15_NAMES,
    letterbox_image,
    resolve_class_names,
)
from tools.inference.utils import draw


def test_letterbox_image_keeps_ratio_and_records_padding():
    image = Image.new("RGB", (100, 50), color=(255, 255, 255))

    resized, resize_pad = letterbox_image(image, (80, 80))

    assert resized.size == (80, 80)
    assert resize_pad["size"].tolist() == [[80.0, 80.0]]
    assert resize_pad["padding"].tolist() == [[0.0, 0.0, 0.0, 40.0]]


def test_draw_obb_draws_polygon_for_scores_above_threshold():
    image = Image.new("RGB", (40, 40), color=(255, 255, 255))
    labels = torch.tensor([[0]])
    boxes = torch.tensor([[[20.0, 20.0, 16.0, 8.0, 0.0]]])
    scores = torch.tensor([[0.9]])

    drawn = draw([image], labels, boxes, scores, thrh=0.5, class_name=["plane"], box_format="xywhr")

    assert drawn.size == image.size
    assert drawn.tobytes() != image.tobytes()


def test_resolve_class_names_uses_checkpoint_then_data_yaml(tmp_path):
    data_yaml = tmp_path / "data.yaml"
    data_yaml.write_text("names:\n  0: plane\n  1: ship\n", encoding="utf-8")
    cfg = {
        "val_dataloader": {
            "dataset": {
                "data_yaml": str(data_yaml),
            }
        }
    }

    assert resolve_class_names({"name": ["a", "b"]}, cfg) == ["a", "b"]
    assert resolve_class_names({}, cfg) == ["plane", "ship"]
    assert resolve_class_names({}, {}) == DEFAULT_DOTA15_NAMES
