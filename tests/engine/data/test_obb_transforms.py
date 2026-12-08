import math

import torch
from PIL import Image

from engine.data.transforms.obb_transforms import (
    ConvertOBBBoxes,
    OBBMosaic,
    OBBPadToSize,
    OBBRandomHorizontalFlip,
    OBBRandomRotate,
    OBBResize,
    OBBSanitize,
)


def _sample():
    image = Image.new("RGB", (100, 80))
    target = {
        "labels": torch.tensor([1], dtype=torch.int64),
        "obb_polygons": torch.tensor(
            [[10.0, 20.0, 50.0, 20.0, 50.0, 40.0, 10.0, 40.0]],
            dtype=torch.float32,
        ),
        "area": torch.tensor([800.0], dtype=torch.float32),
        "orig_size": torch.tensor([100, 80]),
    }
    return image, target


def test_obb_resize_matches_torchvision_resize_size_order():
    image, target = _sample()
    out_image, out_target = OBBResize(size=[200, 160])(image, target)

    assert out_image.size == (160, 200)
    assert torch.allclose(
        out_target["obb_polygons"][0],
        torch.tensor([16.0, 50.0, 80.0, 50.0, 80.0, 100.0, 16.0, 100.0]),
    )


def test_obb_resize_int_matches_torchvision_short_edge_rule():
    image, target = _sample()
    out_image, out_target = OBBResize(size=50)(image, target)

    assert out_image.size == (62, 50)
    assert torch.allclose(
        out_target["obb_polygons"][0],
        torch.tensor([6.2, 12.5, 31.0, 12.5, 31.0, 25.0, 6.2, 25.0]),
    )
    assert out_target["size"].tolist() == [62, 50]


def test_obb_resize_supports_torchvision_max_size():
    image, target = _sample()
    out_image, out_target = OBBResize(size=100, max_size=110)(image, target)

    assert out_image.size == (110, 88)
    assert torch.allclose(
        out_target["obb_polygons"][0],
        torch.tensor([11.0, 22.0, 55.0, 22.0, 55.0, 44.0, 11.0, 44.0]),
    )
    assert out_target["size"].tolist() == [110, 88]


def test_obb_resize_supports_torchvision_size_none_with_max_size():
    image, target = _sample()
    out_image, out_target = OBBResize(size=None, max_size=60)(image, target)

    assert out_image.size == (60, 48)
    assert torch.allclose(
        out_target["obb_polygons"][0],
        torch.tensor([6.0, 12.0, 30.0, 12.0, 30.0, 24.0, 6.0, 24.0]),
    )
    assert out_target["size"].tolist() == [60, 48]


def test_obb_resize_accepts_compose_tuple_call():
    image, target = _sample()
    out_image, out_target, dataset = OBBResize(size=[200, 160])((image, target, object()))

    assert out_image.size == (160, 200)
    assert out_target["size"].tolist() == [160, 200]
    assert dataset is not None


def test_obb_pad_to_size_keeps_bottom_right_padding_coordinates():
    image, target = _sample()
    out_image, out_target = OBBPadToSize(size=[128, 128], fill=0)(image, target)

    assert out_image.size == (128, 128)
    assert torch.allclose(out_target["obb_polygons"], target["obb_polygons"])
    assert out_target["size"].tolist() == [128, 128]


def test_obb_horizontal_flip_mirrors_x_coordinates():
    image, target = _sample()
    out_image, out_target = OBBRandomHorizontalFlip(p=1.0)(image, target)

    assert out_image.size == image.size
    expected_x = torch.tensor([90.0, 50.0, 50.0, 90.0])
    assert torch.allclose(out_target["obb_polygons"][0, 0::2], expected_x)


def test_obb_sanitize_filters_small_polygons():
    image, target = _sample()
    target["obb_polygons"] = torch.tensor(
        [
            [10.0, 20.0, 50.0, 20.0, 50.0, 40.0, 10.0, 40.0],
            [1.0, 1.0, 1.5, 1.0, 1.5, 1.5, 1.0, 1.5],
        ],
        dtype=torch.float32,
    )
    target["labels"] = torch.tensor([1, 0], dtype=torch.int64)
    target["area"] = torch.tensor([800.0, 0.25], dtype=torch.float32)

    _, out_target = OBBSanitize(min_area=1.0)(image, target)

    assert out_target["labels"].tolist() == [1]
    assert out_target["obb_polygons"].shape == (1, 8)


def test_obb_sanitize_filters_out_of_image_polygons():
    image, target = _sample()
    target["obb_polygons"] = torch.tensor(
        [
            [10.0, 20.0, 50.0, 20.0, 50.0, 40.0, 10.0, 40.0],
            [-1.0, 1.0, 10.0, 1.0, 10.0, 10.0, -1.0, 10.0],
        ],
        dtype=torch.float32,
    )
    target["labels"] = torch.tensor([1, 0], dtype=torch.int64)
    target["area"] = torch.tensor([800.0, 99.0], dtype=torch.float32)

    _, out_target = OBBSanitize(min_area=1.0)(image, target)

    assert out_target["labels"].tolist() == [1]
    assert out_target["obb_polygons"].shape == (1, 8)


def test_convert_obb_boxes_outputs_normalized_cxcywhr():
    image, target = _sample()
    _, out_target = ConvertOBBBoxes(normalize=True, angle_factor=math.pi)(image, target)

    assert out_target["boxes"].shape == (1, 5)
    assert torch.isfinite(out_target["boxes"]).all()
    assert torch.all(out_target["boxes"][0, :4] >= 0)
    assert torch.all(out_target["boxes"][0, :4] <= 1)


def test_obb_random_rotate_preserves_shapes_and_finite_polygons():
    image, target = _sample()
    out_image, out_target = OBBRandomRotate(angle_range=45, p=1.0, fill=0)(image, target)

    assert out_image.size == image.size
    assert out_target["obb_polygons"].shape[1] == 8
    assert torch.isfinite(out_target["obb_polygons"]).all()


def test_obb_mosaic_offsets_polygons_and_preserves_primary_metadata():
    transform = OBBMosaic(output_size=[80, 100], probability=1.0, use_cache=False)
    images = [Image.new("RGB", (100, 80), color=i) for i in range(4)]
    targets = []
    for idx in range(4):
        image, target = _sample()
        target["image_id"] = torch.tensor([idx + 1])
        target["idx"] = torch.tensor([idx + 10])
        targets.append(target)

    out_image, out_target = transform.create_mosaic_from_dataset(images, targets, max_height=80, max_width=100)

    assert out_image.size == (200, 160)
    assert out_target["labels"].tolist() == [1, 1, 1, 1]
    assert torch.allclose(
        out_target["obb_polygons"],
        torch.tensor(
            [
                [10.0, 20.0, 50.0, 20.0, 50.0, 40.0, 10.0, 40.0],
                [110.0, 20.0, 150.0, 20.0, 150.0, 40.0, 110.0, 40.0],
                [10.0, 100.0, 50.0, 100.0, 50.0, 120.0, 10.0, 120.0],
                [110.0, 100.0, 150.0, 100.0, 150.0, 120.0, 110.0, 120.0],
            ]
        ),
    )
    assert out_target["area"].tolist() == [800.0, 800.0, 800.0, 800.0]
    assert torch.equal(out_target["image_id"], targets[0]["image_id"])
    assert torch.equal(out_target["idx"], targets[0]["idx"])
    assert torch.equal(out_target["orig_size"], torch.tensor([200, 160]))
    assert torch.equal(out_target["size"], torch.tensor([200, 160]))
    assert torch.equal(out_target["mosaic_source_image_ids"], torch.tensor([1, 2, 3, 4]))
    assert "boxes" not in out_target
