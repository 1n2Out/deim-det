import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.data.dataset.multimodal_obb_dataset import MultimodalOBBDetection


def _write_fixture(root: Path):
    img_dir = root / "images" / "train"
    label_dir = root / "labels" / "train"
    modality_dir = root / "modality_images" / "train"
    npy_dir = root / "modality_npy" / "train"
    for path in (img_dir, label_dir, modality_dir, npy_dir):
        path.mkdir(parents=True)

    Image.new("RGB", (100, 80), color=(10, 20, 30)).save(img_dir / "00001.jpg")
    Image.new("L", (100, 80), color=64).save(modality_dir / "00001.jpg")
    np.save(npy_dir / "00001.npy", np.full((80, 100), 7.0, dtype=np.float32))
    np.savez(npy_dir / "00002.npz", arr_0=np.ones((80, 100), dtype=np.float32))
    (label_dir / "00001.txt").write_text(
        "1 0.10 0.20 0.40 0.20 0.40 0.60 0.10 0.60\n",
        encoding="utf-8",
    )
    data_yaml = root / "data.yaml"
    data_yaml.write_text("names:\n  0: car\n  1: truck\n", encoding="utf-8")
    return img_dir, label_dir, modality_dir, npy_dir, data_yaml


def test_multimodal_obb_detection_loads_image_modality(tmp_path):
    img_dir, label_dir, modality_dir, _, data_yaml = _write_fixture(tmp_path)

    dataset = MultimodalOBBDetection(
        img_folder=img_dir,
        label_folder=label_dir,
        modality_folder=modality_dir,
        data_yaml=data_yaml,
        transforms=None,
        modality_format="image",
    )

    sample, target = dataset[0]

    assert set(sample) == {"rgb", "npy"}
    assert sample["rgb"].size == sample["npy"].size
    assert isinstance(sample["npy"], Image.Image)
    assert sample["npy"].mode == "L"
    assert "obb_polygons" in target


def test_multimodal_obb_detection_loads_npy_or_npz_modality(tmp_path):
    img_dir, label_dir, _, npy_dir, data_yaml = _write_fixture(tmp_path)

    dataset = MultimodalOBBDetection(
        img_folder=img_dir,
        label_folder=label_dir,
        npy_folder=npy_dir,
        data_yaml=data_yaml,
        transforms=None,
        modality_format="npy",
    )

    sample, _ = dataset[0]

    assert sample["npy"].shape[0] == 1
    assert sample["npy"].shape[-2:] == (80, 100)


def test_multimodal_obb_detection_npy_modality_keeps_raw_scale(tmp_path):
    img_dir, label_dir, _, npy_dir, data_yaml = _write_fixture(tmp_path)

    dataset = MultimodalOBBDetection(
        img_folder=img_dir,
        label_folder=label_dir,
        npy_folder=npy_dir,
        data_yaml=data_yaml,
        transforms=None,
        modality_format="npy",
    )

    sample, _ = dataset[0]

    assert torch.all(sample["npy"] == 7.0)


def test_multimodal_obb_detection_exposes_text_cache(tmp_path):
    img_dir, label_dir, modality_dir, _, data_yaml = _write_fixture(tmp_path)
    cache_path = tmp_path / "text_cache.pth"
    torch.save(
        {
            "text_feats": torch.tensor(
                [
                    [1.0, 0.0],
                    [0.0, 1.0],
                ]
            ),
            "prompts": ["a car", "a truck"],
            "categories": ["car", "truck"],
            "prompt_template": "a {}",
        },
        cache_path,
    )

    dataset = MultimodalOBBDetection(
        img_folder=img_dir,
        label_folder=label_dir,
        modality_folder=modality_dir,
        data_yaml=data_yaml,
        transforms=None,
        modality_format="image",
        text_cache_file=str(cache_path),
    )

    assert dataset._text_cache_file == str(cache_path)
    assert torch.equal(dataset.text_cache["car"], torch.tensor([1.0, 0.0]))
