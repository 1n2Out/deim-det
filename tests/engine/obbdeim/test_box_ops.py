import math
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.obbdeim.box_ops import (
    batch_probiou,
    pairwise_chamfer_cost,
    probiou,
    scale_obb_from_resize_pad,
    scale_obb_to_image,
    xywhr_to_corners,
    xywhr_to_poly,
)


def test_probiou_identical_boxes_is_near_one():
    boxes = torch.tensor([[50.0, 40.0, 20.0, 10.0, math.pi / 6]])

    iou = probiou(boxes, boxes)

    assert torch.allclose(iou.squeeze(), torch.tensor(0.9997), atol=5e-4)


def test_batch_probiou_prefers_matching_geometry():
    pred = torch.tensor([[50.0, 40.0, 20.0, 10.0, 0.0]])
    targets = torch.tensor(
        [
            [50.0, 40.0, 20.0, 10.0, 0.0],
            [90.0, 80.0, 20.0, 10.0, 0.0],
        ]
    )

    ious = batch_probiou(pred, targets)

    assert ious.shape == (1, 2)
    assert ious[0, 0] > 0.99
    assert ious[0, 1] < 0.5


def test_scale_obb_to_image_converts_normalized_xywhr_to_pixels():
    boxes = torch.tensor([[[0.5, 0.25, 0.25, 0.5, 0.5]]])
    image_sizes = torch.tensor([[200.0, 100.0]])

    scaled = scale_obb_to_image(boxes, image_sizes, angle_factor=math.pi)

    expected = torch.tensor([[[100.0, 25.0, 50.0, 50.0, math.pi / 2]]])
    assert torch.allclose(scaled, expected)


def test_scale_obb_from_resize_pad_inverts_letterbox_metadata():
    boxes = torch.tensor([[[0.5, 0.5, 0.5, 0.25, 0.25]]])
    orig_sizes = torch.tensor([[8.0, 4.0]])
    resize_pad = {
        "padding": torch.tensor([[0.0, 2.0, 0.0, 2.0]]),
        "size": torch.tensor([[8.0, 8.0]]),
    }

    scaled = scale_obb_from_resize_pad(boxes, orig_sizes, resize_pad, angle_factor=math.pi)

    expected = torch.tensor([[[4.0, 2.0, 4.0, 2.0, math.pi / 4]]])
    assert torch.allclose(scaled, expected)


def test_xywhr_to_poly_returns_four_corners():
    boxes = torch.tensor([[10.0, 20.0, 4.0, 2.0, 0.0]])

    poly = xywhr_to_poly(boxes)

    expected = torch.tensor([[8.0, 19.0, 12.0, 19.0, 12.0, 21.0, 8.0, 21.0]])
    assert torch.allclose(poly, expected)


def test_xywhr_to_corners_returns_batched_corner_tensor():
    boxes = torch.tensor([[10.0, 20.0, 4.0, 2.0, 0.0]])

    corners = xywhr_to_corners(boxes)

    assert corners.shape == (1, 4, 2)
    assert torch.allclose(corners.reshape(1, 8), xywhr_to_poly(boxes))


def test_pairwise_chamfer_cost_is_near_zero_for_identical_boxes():
    boxes = torch.tensor([[50.0, 40.0, 20.0, 10.0, 0.0]])
    image_size = torch.tensor([100.0, 100.0])

    cost = pairwise_chamfer_cost(boxes, boxes, image_size)

    assert cost.shape == (1, 1)
    assert cost.item() < 1e-6


def test_pairwise_chamfer_cost_increases_for_shifted_or_rotated_boxes():
    pred = torch.tensor([[50.0, 40.0, 20.0, 10.0, 0.0]])
    targets = torch.tensor(
        [
            [50.0, 40.0, 20.0, 10.0, 0.0],
            [70.0, 40.0, 20.0, 10.0, 0.0],
            [50.0, 40.0, 20.0, 10.0, math.pi / 2],
        ]
    )
    image_size = torch.tensor([100.0, 100.0])

    cost = pairwise_chamfer_cost(pred, targets, image_size)

    assert cost[0, 0] < cost[0, 1]
    assert cost[0, 0] < cost[0, 2]
