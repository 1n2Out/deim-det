import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.dataset.convert_brisc_to_coco import (
    ALL_CLASSES,
    convert_dataset,
    discover_samples,
    mask_bbox,
    source_inventory,
    split_samples,
)


def make_source(root):
    for split, count in (("train", 3), ("test", 1)):
        for category_index, category in enumerate(ALL_CLASSES):
            folder = root / "classification_task" / split / category
            folder.mkdir(parents=True)
            for index in range(count):
                filename = f"{split}_{category}_{index}.png"
                color = (20 + category_index * 40, index * 40, 150 if split == "test" else 30)
                path = folder / filename
                Image.new("RGB", (6, 5), color=color).save(path)
                if category != "no_tumor":
                    images = root / "segmentation_task" / split / "images"
                    masks = root / "segmentation_task" / split / "masks"
                    images.mkdir(parents=True, exist_ok=True)
                    masks.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, images / filename)
                    mask = np.full((5, 6), 3, dtype=np.uint8)
                    mask[1:3, 1:4] = 250
                    Image.fromarray(mask).save(masks / filename)
    return root


def test_bbox_rejects_background_ringing_and_keeps_edge_pixels(tmp_path):
    path = tmp_path / "mask.png"
    mask = np.full((5, 6), 7, dtype=np.uint8)
    mask[2:5, 3:6] = 255
    Image.fromarray(mask).save(path)

    result = mask_bbox(path, (6, 5))

    assert result["bbox"] == [3, 2, 3, 3]
    assert result["foreground_pixels"] == 9
    assert result["ignored_low_gray_pixels"] == 21


@pytest.mark.parametrize("size,expected,error", [
    ((6, 5), (7, 5), "size mismatch"),
    ((6, 5), (6, 5), "Empty tumor mask"),
])
def test_bad_positive_masks_are_not_silently_converted(tmp_path, size, expected, error):
    path = tmp_path / "mask.png"
    Image.new("L", size).save(path)
    with pytest.raises(ValueError, match=error):
        mask_bbox(path, expected)


def test_conversion_preserves_sources_and_builds_detection_splits(tmp_path):
    source = make_source(tmp_path / "source")
    output = tmp_path / "converted"
    before = source_inventory(source)

    report = convert_dataset(source, output)

    assert source_inventory(source) == before
    assert report["source_unchanged"] is True
    assert report["splits"]["train_original"]["images"] == 12
    assert report["splits"]["train"]["images"] == 8
    assert report["splits"]["val"]["images"] == 4
    assert report["splits"]["test"]["images"] == 4
    assert report["splits"]["train_original"]["annotations"] == 9
    assert report["copied_images_verified"] == 16
    for split in ("train_original", "train", "val", "test"):
        coco = json.loads((output / "annotations" / f"instances_{split}.json").read_text(encoding="utf-8"))
        assert [c["id"] for c in coco["categories"]] == [0, 1, 2]
        assert all(a["bbox"] == [1, 1, 3, 2] and a["area"] == 6 for a in coco["annotations"])
        annotated_ids = {a["image_id"] for a in coco["annotations"]}
        for image in coco["images"]:
            assert (output / "images" / image["file_name"]).is_file()
            assert (image["id"] in annotated_ids) == ("no_tumor" not in image["file_name"])
    assert not (output / "CONVERSION_FAILED.txt").exists()


def test_cross_test_duplicate_is_only_excluded_from_recommended_training(tmp_path):
    source = make_source(tmp_path / "source")
    train_image = source / "classification_task/train/glioma/train_glioma_2.png"
    test_image = source / "classification_task/test/glioma/test_glioma_0.png"
    shutil.copyfile(test_image, train_image)
    shutil.copyfile(test_image, source / "segmentation_task/train/images/train_glioma_2.png")
    before = source_inventory(source)
    output = tmp_path / "converted"

    report = convert_dataset(source, output)

    assert source_inventory(source) == before
    assert report["excluded_train_test_duplicates"] == ["classification_task/train/glioma/train_glioma_2.png"]
    assert report["splits"]["train_original"]["images"] == 12
    assert report["splits"]["test"]["images"] == 4
    assert report["splits"]["train"]["images"] + report["splits"]["val"]["images"] == 11
    assert (output / "images/train/train_glioma_2.png").read_bytes() == train_image.read_bytes()
    with (output / "split_manifest.csv").open(encoding="utf-8", newline="") as stream:
        excluded = [row for row in csv.DictReader(stream) if row["recommended_split"].startswith("excluded")]
    assert len(excluded) == 1


def test_identical_train_images_stay_in_the_same_holdout_group(tmp_path):
    source = make_source(tmp_path / "source")
    image = source / "classification_task/train/glioma/train_glioma_0.png"
    duplicate = source / "classification_task/train/glioma/train_glioma_1.png"
    shutil.copyfile(image, duplicate)
    shutil.copyfile(image, source / "segmentation_task/train/images/train_glioma_1.png")
    samples = discover_samples(source, source_inventory(source), 127)

    first = split_samples(samples, 0.1, 42)
    second = split_samples(samples, 0.1, 42)

    assert first == second
    train, val, test = first[1:4]
    train_hashes, val_hashes, test_hashes = [{s["sha256"] for s in subset} for subset in (train, val, test)]
    assert not train_hashes & val_hashes
    assert not train_hashes & test_hashes
    assert not val_hashes & test_hashes


def test_existing_output_is_never_overwritten(tmp_path):
    source = make_source(tmp_path / "source")
    output = tmp_path / "converted"
    output.mkdir()
    sentinel = output / "keep.txt"
    sentinel.write_text("keep", encoding="utf-8")
    with pytest.raises(FileExistsError):
        convert_dataset(source, output)
    assert sentinel.read_text(encoding="utf-8") == "keep"


def test_output_inside_source_is_rejected_without_creating_files(tmp_path):
    source = make_source(tmp_path / "source")
    output = source / "derived"
    before = source_inventory(source)
    with pytest.raises(ValueError, match="separate"):
        convert_dataset(source, output)
    assert not output.exists()
    assert source_inventory(source) == before


def test_missing_mask_fails_before_creating_output(tmp_path):
    source = make_source(tmp_path / "source")
    (source / "segmentation_task/train/masks/train_glioma_0.png").unlink()
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match="Missing tumor mask"):
        convert_dataset(source, output)
    assert not output.exists()


def test_release_manifest_mismatch_fails_before_output(tmp_path):
    source = make_source(tmp_path / "source")
    sample = next((source / "classification_task/train/glioma").glob("*.png"))
    with (source / "manifest.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["relative_path", "sha256", "file_size_bytes"])
        writer.writeheader()
        writer.writerow({"relative_path": sample.relative_to(source).as_posix(), "sha256": "0" * 64,
                         "file_size_bytes": sample.stat().st_size})
    output = tmp_path / "converted"
    with pytest.raises(ValueError, match="checksum mismatch"):
        convert_dataset(source, output)
    assert not output.exists()
