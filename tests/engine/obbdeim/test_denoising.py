import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.obbdeim.denoising import get_contrastive_denoising_training_group


def test_obb_denoising_keeps_five_dim_boxes_and_angle():
    class_embed = torch.nn.Embedding(4, 8, padding_idx=3)
    targets = [
        {
            "labels": torch.tensor([1], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.25]], dtype=torch.float32),
        }
    ]

    _, boxes_unact, attn_mask, dn_meta = get_contrastive_denoising_training_group(
        targets,
        num_classes=3,
        num_queries=5,
        class_embed=class_embed,
        num_denoising=2,
        label_noise_ratio=0.0,
        box_noise_scale=0.0,
    )

    boxes = boxes_unact.sigmoid()
    assert boxes.shape[-1] == 5
    assert torch.allclose(boxes[..., 4], torch.full_like(boxes[..., 4], 0.25))
    assert attn_mask.shape == (dn_meta["dn_num_split"][0] + 5, dn_meta["dn_num_split"][0] + 5)


def test_obb_denoising_wraps_negative_angles_before_inverse_sigmoid():
    class_embed = torch.nn.Embedding(4, 8, padding_idx=3)
    targets = [
        {
            "labels": torch.tensor([1], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, -0.25]], dtype=torch.float32),
        }
    ]

    _, boxes_unact, _, _ = get_contrastive_denoising_training_group(
        targets,
        num_classes=3,
        num_queries=5,
        class_embed=class_embed,
        num_denoising=2,
        label_noise_ratio=0.0,
        box_noise_scale=0.0,
        angle_noise_scale=0.0,
    )

    boxes = boxes_unact.sigmoid()
    assert torch.allclose(boxes[..., 4], torch.full_like(boxes[..., 4], 0.75))


def test_obb_denoising_noise_mode_controls_angle_noise():
    torch.manual_seed(0)
    class_embed = torch.nn.Embedding(4, 8, padding_idx=3)
    targets = [
        {
            "labels": torch.tensor([1], dtype=torch.int64),
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.5]], dtype=torch.float32),
        }
    ]

    _, xyxy_boxes_unact, _, _ = get_contrastive_denoising_training_group(
        targets,
        num_classes=3,
        num_queries=5,
        class_embed=class_embed,
        num_denoising=2,
        label_noise_ratio=0.0,
        box_noise_scale=1.0,
        noise_mode="xyxy",
    )
    _, xyxya_boxes_unact, _, _ = get_contrastive_denoising_training_group(
        targets,
        num_classes=3,
        num_queries=5,
        class_embed=class_embed,
        num_denoising=2,
        label_noise_ratio=0.0,
        box_noise_scale=1.0,
        noise_mode="xyxya",
        angle_noise_scale=1.0,
    )

    xyxy_boxes = xyxy_boxes_unact.sigmoid()
    xyxya_boxes = xyxya_boxes_unact.sigmoid()
    assert torch.allclose(xyxy_boxes[..., 4], torch.full_like(xyxy_boxes[..., 4], 0.5))
    assert not torch.allclose(xyxya_boxes[..., 4], torch.full_like(xyxya_boxes[..., 4], 0.5))
