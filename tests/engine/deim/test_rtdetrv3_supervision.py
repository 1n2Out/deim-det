import torch

from engine.deim.rtdetrv3_supervision import build_group_attn_mask, make_mgsa_query_mask, repeat_targets


def test_group_mask_blocks_cross_group_edges_and_keeps_diagonal_open():
    first = torch.zeros(2, 2, dtype=torch.bool)
    second = make_mgsa_query_mask(3, 0.5, generator=torch.Generator().manual_seed(1))
    mask = build_group_attn_mask([first, second])
    assert not mask[:2, :2].any()
    assert mask[:2, 2:].all() and mask[2:, :2].all()
    assert not second.diagonal().any()


def test_repeat_targets_tiles_instance_fields_and_preserves_metadata():
    target = {
        "labels": torch.tensor([1, 2]),
        "boxes": torch.arange(8).reshape(2, 4).float(),
        "masks": torch.ones(2, 2, 2),
        "text_feats": torch.randn(3, 4),
        "image_id": 7,
    }
    repeated = repeat_targets([target], 3)[0]
    assert torch.equal(repeated["labels"], target["labels"].repeat(3))
    assert torch.equal(repeated["boxes"], target["boxes"].repeat(3, 1))
    assert torch.equal(repeated["masks"], target["masks"].repeat(3, 1, 1))
    assert repeated["text_feats"] is target["text_feats"] and repeated["image_id"] == 7


def test_repeat_targets_keeps_empty_tensors_empty():
    target = {"labels": torch.empty(0, dtype=torch.long), "boxes": torch.empty(0, 4)}
    repeated = repeat_targets([target], 4)[0]
    assert repeated["labels"].shape == (0,) and repeated["boxes"].shape == (0, 4)
