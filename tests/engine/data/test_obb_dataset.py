from pathlib import Path

import torch
from PIL import Image

from engine.data.dataset.obb_dataset import OBBDetection


def _write_fixture(root: Path):
    img_dir = root / "images" / "train"
    label_dir = root / "labels" / "train"
    img_dir.mkdir(parents=True)
    label_dir.mkdir(parents=True)

    Image.new("RGB", (100, 80), color=(10, 20, 30)).save(img_dir / "P0001.jpg")
    (label_dir / "P0001.txt").write_text(
        "1 0.10 0.20 0.40 0.20 0.40 0.60 0.10 0.60\n",
        encoding="utf-8",
    )
    data_yaml = root / "data.yaml"
    data_yaml.write_text(
        "names:\n  0: plane\n  1: ship\n",
        encoding="utf-8",
    )
    return img_dir, label_dir, data_yaml


def test_obb_detection_reads_yolo_obb_labels(tmp_path):
    img_dir, label_dir, data_yaml = _write_fixture(tmp_path)

    dataset = OBBDetection(
        img_folder=str(img_dir),
        label_folder=str(label_dir),
        data_yaml=str(data_yaml),
        transforms=None,
    )

    image, target = dataset[0]

    assert image.size == (100, 80)
    assert target["labels"].tolist() == [1]
    assert target["obb_polygons"].shape == (1, 8)
    assert torch.allclose(
        target["obb_polygons"][0],
        torch.tensor([10.0, 16.0, 40.0, 16.0, 40.0, 48.0, 10.0, 48.0]),
    )
    assert target["orig_size"].tolist() == [100, 80]
    assert dataset.category2name == {0: "plane", 1: "ship"}


def test_obb_detection_handles_empty_label_file(tmp_path):
    img_dir, label_dir, data_yaml = _write_fixture(tmp_path)
    (label_dir / "P0001.txt").write_text("", encoding="utf-8")

    dataset = OBBDetection(
        img_folder=str(img_dir),
        label_folder=str(label_dir),
        data_yaml=str(data_yaml),
        transforms=None,
    )

    _, target = dataset[0]

    assert target["labels"].shape == (0,)
    assert target["obb_polygons"].shape == (0, 8)
    assert target["area"].shape == (0,)


def test_obb_detection_ignores_inherited_coco_dataset_fields(tmp_path):
    img_dir, label_dir, data_yaml = _write_fixture(tmp_path)

    dataset = OBBDetection(
        img_folder=str(img_dir),
        label_folder=str(label_dir),
        data_yaml=str(data_yaml),
        transforms=None,
        ann_file="/unused/instances.json",
        return_masks=False,
    )

    assert len(dataset) == 1


def test_obb_detection_exposes_text_lists_and_lazy_text_cache(tmp_path):
    img_dir, label_dir, data_yaml = _write_fixture(tmp_path)
    cache_path = tmp_path / "text_cache.pth"
    torch.save(
        {
            "text_feats": torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                ]
            ),
            "prompts": ["a plane", "a ship"],
            "categories": ["plane", "ship"],
            "prompt_template": "a {}",
        },
        cache_path,
    )

    dataset = OBBDetection(
        img_folder=str(img_dir),
        label_folder=str(label_dir),
        data_yaml=str(data_yaml),
        transforms=None,
        text_cache_file=str(cache_path),
    )

    assert dataset.text_list == ["plane", "ship"]
    assert dataset.detect_text_list == dataset.text_list
    assert torch.equal(dataset.text_cache["plane"], torch.tensor([1.0, 0.0]))
    assert torch.equal(dataset.text_cache["ship"], torch.tensor([0.0, 1.0]))
