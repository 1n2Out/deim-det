import sys
from pathlib import Path

import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.ovdeim.ovdeim import OVDEIM
from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.matcher import HungarianMatcher
from engine.extre_module.tasks import OVDEIM_MG


class _DummyBackbone(nn.Module):
    def forward(self, x):
        return [x, torch.nn.functional.avg_pool2d(x, kernel_size=2)]


class _IdentityEncoder(nn.Module):
    def forward(self, x):
        return x


class _RecordingDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_text_feats = None
        self.last_targets = None

    def forward(self, feats, targets=None, text_feats=None):
        self.last_text_feats = text_feats
        self.last_targets = targets
        return {"pred_logits": torch.zeros(feats[0].shape[0], 2, 3), "pred_boxes": torch.zeros(feats[0].shape[0], 2, 4)}


class _ConvertibleModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.converted = False

    def convert_to_deploy(self):
        self.converted = True


def _make_criterion():
    matcher = HungarianMatcher(
        weight_dict={"cost_class": 2, "cost_bbox": 5, "cost_giou": 2},
        use_focal_loss=True,
        alpha=0.25,
        gamma=2.0,
    )
    return DEIMCriterion(
        matcher=matcher,
        weight_dict={"loss_mal": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0},
        losses=["mal", "boxes"],
        num_classes=3,
    )


def test_ovdeim_uses_cached_text_features_for_eval(tmp_path):
    cache_path = tmp_path / "text_cache.pth"
    torch.save(
        {
            "text_feats": torch.randn(3, 16),
            "prompts": ["a photo of a cat", "a photo of a dog", "a photo of a bird"],
            "categories": ["cat", "dog", "bird"],
            "prompt_template": "a photo of a {}",
        },
        cache_path,
    )

    decoder = _RecordingDecoder()
    model = OVDEIM(
        backbone=_DummyBackbone(),
        encoder=_IdentityEncoder(),
        decoder=decoder,
        img_dim=8,
        text_dim=16,
        text_adapter_layers=1,
        text_cache_file=str(cache_path),
    )

    model.eval()
    inputs = torch.randn(2, 8, 8, 8)
    outputs = model(inputs)

    assert outputs["pred_logits"].shape == (2, 2, 3)
    assert decoder.last_targets is None
    assert decoder.last_text_feats.shape == (2, 3, 8)


def test_ovdeim_uses_cached_text_features_when_targets_lack_text_feats(tmp_path):
    cache_path = tmp_path / "text_cache.pth"
    torch.save(
        {
            "text_feats": torch.randn(3, 16),
            "prompts": ["a photo of a cat", "a photo of a dog", "a photo of a bird"],
            "categories": ["cat", "dog", "bird"],
            "prompt_template": "a photo of a {}",
        },
        cache_path,
    )

    decoder = _RecordingDecoder()
    model = OVDEIM(
        backbone=_DummyBackbone(),
        encoder=_IdentityEncoder(),
        decoder=decoder,
        img_dim=8,
        text_dim=16,
        text_adapter_layers=1,
        text_cache_file=str(cache_path),
    )

    inputs = torch.randn(2, 8, 8, 8)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
        },
        {
            "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2]], dtype=torch.float32),
            "labels": torch.tensor([0], dtype=torch.int64),
        },
    ]

    outputs = model(inputs, targets=targets)

    assert outputs["pred_logits"].shape == (2, 2, 3)
    assert decoder.last_targets is targets
    assert decoder.last_text_feats.shape == (2, 3, 8)


def test_ovdeim_stacks_per_sample_target_text_features():
    decoder = _RecordingDecoder()
    model = OVDEIM(
        backbone=_DummyBackbone(),
        encoder=_IdentityEncoder(),
        decoder=decoder,
        img_dim=8,
        text_dim=16,
        text_adapter_layers=1,
        text_cache_file=None,
    )

    inputs = torch.randn(2, 8, 8, 8)
    sample_a = torch.randn(3, 16)
    sample_b = torch.randn(3, 16)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
            "text_feats": sample_a,
        },
        {
            "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2]], dtype=torch.float32),
            "labels": torch.tensor([0], dtype=torch.int64),
            "text_feats": sample_b,
        },
    ]

    model(inputs, targets=targets)

    assert decoder.last_targets is targets
    assert decoder.last_text_feats.shape == (2, 3, 8)
    assert not torch.allclose(decoder.last_text_feats[0], decoder.last_text_feats[1])


def test_ovdeim_deploy_calls_convertible_children(tmp_path):
    cache_path = tmp_path / "text_cache.pth"
    torch.save(
        {
            "text_feats": torch.randn(3, 16),
            "prompts": ["a photo of a cat", "a photo of a dog", "a photo of a bird"],
            "categories": ["cat", "dog", "bird"],
            "prompt_template": "a photo of a {}",
        },
        cache_path,
    )

    decoder = _RecordingDecoder()
    model = OVDEIM(
        backbone=_DummyBackbone(),
        encoder=_IdentityEncoder(),
        decoder=decoder,
        img_dim=8,
        text_dim=16,
        text_adapter_layers=1,
        text_cache_file=str(cache_path),
    )
    convertible = _ConvertibleModule()
    model.add_module("convertible", convertible)

    deployed = model.deploy()

    assert deployed is model
    assert not model.training
    assert convertible.converted is True


def test_ovdeim_criterion_flattens_targets_and_returns_losses():
    criterion = _make_criterion()

    outputs = {
        "pred_logits": torch.randn(2, 4, 3, requires_grad=True),
        "pred_boxes": torch.sigmoid(torch.randn(2, 4, 4, requires_grad=True)),
        "aux_outputs": [
            {
                "pred_logits": torch.randn(2, 4, 3, requires_grad=True),
                "pred_boxes": torch.sigmoid(torch.randn(2, 4, 4, requires_grad=True)),
            }
        ],
        "enc_aux_outputs": [
            {
                "pred_logits": torch.randn(2, 4, 3, requires_grad=True),
                "pred_boxes": torch.sigmoid(torch.randn(2, 4, 4, requires_grad=True)),
            }
        ],
        "enc_meta": {"class_agnostic": False},
    }
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.3, 0.3]], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
        },
        {
            "boxes": torch.tensor([[0.3, 0.3, 0.2, 0.2], [0.7, 0.7, 0.1, 0.1]], dtype=torch.float32),
            "labels": torch.tensor([0, 2], dtype=torch.int64),
        },
    ]

    losses = criterion(outputs, targets)

    assert {"loss_mal", "loss_bbox", "loss_giou"} <= set(losses.keys())
    total = sum(losses.values())
    assert torch.isfinite(total)
    total.backward()
    assert outputs["pred_logits"].grad is not None


def test_ovdeim_criterion_solver_lifecycle_hooks():
    criterion = _make_criterion()
    model = nn.Linear(4, 4)

    criterion.set_model(model)
    criterion.set_epoch(3)
    criterion.reset_model()

    assert criterion.epoch == 3
    assert criterion.matcher.epoch == 3
    assert criterion.model is None


class _MGLayer(nn.Identity):
    f = -1
    i = 0


class _MGDecoder(_RecordingDecoder):
    f = [0]


class _MGAuxHead(nn.Module):
    def forward(self, features):
        batch_size = features[0].shape[0]
        return {"pred_logits": torch.zeros(batch_size, 1, 4)}


def test_ovdeim_mg_runs_fixed_class_o2m_c_only_during_training():
    model = OVDEIM_MG.__new__(OVDEIM_MG)
    nn.Module.__init__(model)
    model.backbone = nn.Sequential(_MGLayer())
    model.encoder = nn.Sequential()
    model.decoder = _MGDecoder()
    model.o2m_c = _MGAuxHead()
    model.text_adapter = nn.Identity()
    model.register_buffer("text_feats", torch.randn(7, 4), persistent=False)
    model.save = [0]
    images = torch.randn(2, 3, 8, 8)

    train_outputs = model.train()(images)
    eval_outputs = model.eval()(images)

    assert train_outputs["o2m_c"]["pred_logits"].shape[-1] == 4
    assert model.decoder.last_text_feats.shape == (2, 7, 4)
    assert "o2m_c" not in eval_outputs
