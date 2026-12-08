from pathlib import Path

import pytest

from tools.ov.category_loader import load_categories


def test_load_categories_reads_coco_json(tmp_path: Path):
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(
        '{"categories": [{"id": 2, "name": "dog"}, {"id": 1, "name": "cat"}]}',
        encoding="utf-8",
    )

    assert load_categories(ann_path) == [
        {"id": 1, "name": "cat"},
        {"id": 2, "name": "dog"},
    ]


def test_load_categories_reads_coco_json_without_json_suffix(tmp_path: Path):
    ann_path = tmp_path / "instances"
    ann_path.write_text(
        '{"categories": [{"id": 2, "name": "dog"}, {"id": 1, "name": "cat"}]}',
        encoding="utf-8",
    )

    assert load_categories(ann_path) == [
        {"id": 1, "name": "cat"},
        {"id": 2, "name": "dog"},
    ]


def test_load_categories_reads_obb_data_yaml_mapping_names(tmp_path: Path):
    ann_path = tmp_path / "data.yaml"
    ann_path.write_text(
        "names:\n"
        "  1: ship\n"
        "  0: plane\n",
        encoding="utf-8",
    )

    assert load_categories(ann_path) == [
        {"id": 0, "name": "plane"},
        {"id": 1, "name": "ship"},
    ]


def test_load_categories_reads_obb_data_yaml_list_names(tmp_path: Path):
    ann_path = tmp_path / "data.yaml"
    ann_path.write_text("names: [plane, ship]\n", encoding="utf-8")

    assert load_categories(ann_path) == [
        {"id": 0, "name": "plane"},
        {"id": 1, "name": "ship"},
    ]


def test_load_categories_rejects_yaml_without_names(tmp_path: Path):
    ann_path = tmp_path / "data.yaml"
    ann_path.write_text("path: /datasets/obb\n", encoding="utf-8")

    with pytest.raises(ValueError, match="No categories or names found"):
        load_categories(ann_path)
