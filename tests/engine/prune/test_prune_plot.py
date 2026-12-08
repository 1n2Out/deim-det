import csv

import pytest
import torch
from torch import nn

from engine.prune import collect_layer_stats, model_stats, plot_prune_layer_compare, run_pruning


class Head(nn.Module):
    def __init__(self, c1):
        super().__init__()
        self.proj = nn.Conv2d(c1, 4, 1)

    def forward(self, feats, targets=None):
        return {"pred": self.proj(feats[0])}


class NativeDEIMLike(nn.Module):
    """Mirrors engine.deim.deim.DEIM: backbone -> encoder -> decoder(features, targets)."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, 32, 3, padding=1), nn.ReLU())
        self.encoder = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.ReLU())
        self.decoder = Head(32)

    def forward(self, x, targets=None):
        return self.decoder([self.encoder(self.backbone(x))], targets)


def _yaml_block(module, i, f):
    module.i, module.f, module.type = i, f, f"tests.{type(module).__name__}"
    return module


class Concat(nn.Module):
    def forward(self, x):
        return torch.cat(x, 1)


class MGLike(nn.Module):
    """Mirrors engine.extre_module.tasks.DEIM_MG: YAML layers with from-indices plus a decoder."""

    def __init__(self):
        super().__init__()
        self.backbone = nn.Sequential(
            _yaml_block(nn.Conv2d(3, 32, 3, padding=1), 0, -1),
            _yaml_block(nn.Conv2d(32, 32, 3, padding=1), 1, -1),
        )
        self.encoder = nn.Sequential(_yaml_block(Concat(), 2, [-1, 0]))
        self.decoder = _yaml_block(Head(64), 3, [2])
        self.save = [0, 2]
        self.extra = nn.Parameter(torch.ones(1))  # like text_adapter / o2m_c: outside every YAML layer

    def forward(self, x, targets=None):
        y = []
        for m in [*self.backbone.children(), *self.encoder.children()]:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return self.decoder([y[j] for j in self.decoder.f], targets)


def test_native_deim_rows_are_backbone_encoder_decoder():
    model = NativeDEIMLike()
    inputs = (torch.rand(1, 3, 16, 16),)
    rows = collect_layer_stats(model, inputs)
    assert model.training  # train/eval mode is restored
    flops, params = model_stats(model, inputs)

    assert [row["name"] for row in rows] == ["backbone", "encoder", "decoder"]
    assert rows[0]["type"] == "Sequential" and rows[2]["type"] == "Head"
    assert sum(row["params"] for row in rows) == params
    assert sum(row["flops"] for row in rows) * 1e9 == pytest.approx(flops, rel=1e-6)


def test_mg_rows_follow_yaml_layers_and_keep_totals_exact():
    model = MGLike()
    inputs = (torch.rand(1, 3, 16, 16),)
    rows = collect_layer_stats(model, inputs)
    flops, params = model_stats(model, inputs)

    assert [row["name"] for row in rows] == ["0-Conv2d", "1-Conv2d", "2-Concat", "3-Head", "others"]
    assert rows[-1]["params"] == 1
    assert sum(row["params"] for row in rows) == params
    assert sum(row["flops"] for row in rows) * 1e9 == pytest.approx(flops, rel=1e-6)


def test_pruned_layer_stats_drop_and_plot_writes_png_and_csv(tmp_path):
    model = MGLike()
    inputs = (torch.rand(1, 3, 16, 16),)
    before = collect_layer_stats(model, inputs)
    result = run_pruning(model, inputs, "l1", speed_up=1.2, round_to=None)
    after = collect_layer_stats(model, inputs, total=(result["after_flops"], result["after_params"]))

    assert [row["name"] for row in after] == [row["name"] for row in before]
    assert after[0]["params"] < before[0]["params"]
    assert sum(row["flops"] for row in after) < sum(row["flops"] for row in before)

    png = plot_prune_layer_compare(before, after, tmp_path)
    assert png.exists() and png.stat().st_size > 0
    with (tmp_path / "prune_layer_stats.csv").open() as f:
        table = list(csv.DictReader(f))
    assert [row["name"] for row in table] == [*(row["name"] for row in before), "total"]
    assert float(table[-1]["flops_reduce%"]) > 0
