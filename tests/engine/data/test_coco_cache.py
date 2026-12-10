import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from pycocotools import mask as mask_util

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data.dataset.coco_dataset import CocoDetection


def _write_coco_dataset(tmp_path: Path, *, segmentation):
    img_dir = tmp_path / "images"
    img_dir.mkdir(parents=True, exist_ok=True)

    width, height = 8, 6
    file_name = "img_1.jpg"
    Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)).save(img_dir / file_name)

    ann_path = tmp_path / "instances.json"
    ann_path.write_text(
        json.dumps(
            {
                "images": [{"id": 1, "file_name": file_name, "width": width, "height": height}],
                "annotations": [
                    {
                        "id": 1,
                        "image_id": 1,
                        "category_id": 1,
                        "bbox": [1.0, 1.0, 2.0, 2.0],
                        "area": 4.0,
                        "iscrowd": 0,
                        "segmentation": segmentation,
                    }
                ],
                "categories": [{"id": 1, "name": "person"}],
            }
        )
    )
    return img_dir, ann_path


def test_coco_ram_cache_allows_original_size_cache_without_mutating_coco_metadata(tmp_path: Path):
    img_dir, ann_path = _write_coco_dataset(
        tmp_path,
        segmentation=[[1.0, 1.0, 3.0, 1.0, 3.0, 3.0, 1.0, 3.0]],
    )

    dataset = CocoDetection(
        img_folder=str(img_dir),
        ann_file=str(ann_path),
        transforms=None,
        return_masks=False,
        cache_imgsz=None,
        ram_cache=True,
    )

    image, target = dataset.load_item(0)

    assert dataset.cache_flag is True
    assert image.size == (8, 6)
    assert dataset.coco.imgs[1]["width"] == 8
    assert dataset.coco.imgs[1]["height"] == 6
    assert torch.equal(target["boxes"], torch.tensor([[1.0, 1.0, 3.0, 3.0]]))


def test_coco_ram_cache_rle_at_original_size_uses_defined_dimensions(tmp_path: Path):
    mask = np.zeros((6, 8), dtype=np.uint8)
    mask[1:3, 1:3] = 1
    rle = mask_util.encode(np.asfortranarray(mask))
    rle["counts"] = rle["counts"].decode("ascii")

    img_dir, ann_path = _write_coco_dataset(tmp_path, segmentation=rle)

    dataset = CocoDetection(
        img_folder=str(img_dir),
        ann_file=str(ann_path),
        transforms=None,
        return_masks=False,
        cache_imgsz=None,
        ram_cache=True,
    )

    _, target = dataset.load_item(0)

    assert torch.equal(target["boxes"], torch.tensor([[1.0, 1.0, 3.0, 3.0]]))
