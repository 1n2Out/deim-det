import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data.transforms.mosaic import Mosaic
from engine.data.transforms.multimodal_mosaic import MultimodalMosaic


def _target(image_id, offset):
    return {
        "boxes": torch.tensor([[1.0, 1.0, 3.0, 3.0]]) + offset,
        "labels": torch.tensor([image_id]),
        "area": torch.tensor([4.0]),
        "iscrowd": torch.tensor([0]),
        "masks": torch.ones((1, 4, 4), dtype=torch.uint8) * image_id,
        "keypoints": torch.tensor([[[1.0, 2.0, 2.0], [3.0, 4.0, 0.0]]]),
        "mixup": torch.tensor([1.0]),
        "image_id": torch.tensor([image_id]),
        "idx": torch.tensor([image_id + 10]),
        "orig_size": torch.tensor([4, 4]),
        "size": torch.tensor([4, 4]),
        "padding": torch.tensor([9, 9, 9, 9]),
        "resize_pad_size": torch.tensor([32, 32]),
        "texts": [f"class-{image_id}", "background"],
        "text_feats": torch.full((2, 3), float(image_id)),
    }


def test_mosaic_merges_only_instance_fields_and_preserves_primary_metadata():
    transform = Mosaic(output_size=4, probability=1.0, use_cache=False)
    images = [Image.new("RGB", (4, 4), color=i) for i in range(4)]
    targets = [_target(i + 1, 0) for i in range(4)]

    _, merged = transform.create_mosaic_from_dataset(images, targets, max_height=4, max_width=4)

    assert merged["boxes"].shape == (4, 4)
    assert merged["labels"].tolist() == [1, 2, 3, 4]
    assert merged["area"].shape == (4,)
    assert merged["iscrowd"].shape == (4,)
    assert merged["masks"].shape == (4, 8, 8)
    assert merged["keypoints"].shape == (4, 2, 3)
    assert merged["keypoints"][1, :, :2].tolist() == [[5.0, 2.0], [7.0, 4.0]]
    assert merged["keypoints"][1, :, 2].tolist() == [2.0, 0.0]
    assert merged["mixup"].shape == (4,)

    assert torch.equal(merged["image_id"], targets[0]["image_id"])
    assert torch.equal(merged["idx"], targets[0]["idx"])
    assert torch.equal(merged["orig_size"], torch.tensor([8, 8]))
    assert torch.equal(merged["size"], torch.tensor([8, 8]))
    assert torch.equal(merged["padding"], targets[0]["padding"])
    assert torch.equal(merged["resize_pad_size"], targets[0]["resize_pad_size"])
    assert merged["texts"] == targets[0]["texts"]
    assert torch.equal(merged["text_feats"], targets[0]["text_feats"])
    assert torch.equal(merged["mosaic_source_image_ids"], torch.tensor([1, 2, 3, 4]))


def test_multimodal_mosaic_uses_same_target_merge_policy():
    transform = MultimodalMosaic(output_size=4, probability=1.0, use_cache=False)
    mosaic_samples = []
    for i in range(4):
        value = i + 1
        sample = {
            "rgb": Image.new("RGB", (4, 4), color=value),
            "npy": torch.full((1, 4, 4), float(value)),
        }
        mosaic_samples.append({"sample": sample, "target": _target(value, 0)})

    _, merged = transform.create_mosaic(mosaic_samples, max_height=4, max_width=4)

    assert merged["boxes"].shape == (4, 4)
    assert merged["labels"].tolist() == [1, 2, 3, 4]
    assert torch.equal(merged["image_id"], mosaic_samples[0]["target"]["image_id"])
    assert torch.equal(merged["orig_size"], torch.tensor([8, 8]))
    assert merged["texts"] == mosaic_samples[0]["target"]["texts"]
    assert torch.equal(merged["text_feats"], mosaic_samples[0]["target"]["text_feats"])
    assert torch.equal(merged["mosaic_source_image_ids"], torch.tensor([1, 2, 3, 4]))
