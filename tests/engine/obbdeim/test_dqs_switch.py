import torch

from engine.obbdeim.dqs_decoder import DQSOBBDFINETransformer


def test_density_ranking_switches_at_threshold():
    decoder = DQSOBBDFINETransformer(
        num_classes=1, hidden_dim=32, feat_channels=[32], feat_strides=[8],
        num_levels=1, num_layers=1, nhead=4, num_points=[2],
        dim_feedforward=64, num_denoising=0, num_queries=1,
        using_densitymap_iter=2, densitymap_temperature=1,
    )
    memory = torch.tensor([[[10.0], [20.0]]])
    logits = torch.tensor([[[2.0], [1.0]]])
    anchors = torch.zeros(1, 2, 5)
    density = torch.tensor([[0.1, 1.0]])
    decoder.iter = 1
    before = decoder._select_topk_density(memory, logits, anchors, density, 1)
    decoder.iter = 2
    after = decoder._select_topk_density(memory, logits, anchors, density, 1)
    assert before[0].item() == 10.0
    assert after[0].item() == 20.0

    anchors[:, 1] = torch.inf
    for iteration in (1, 2):
        decoder.iter = iteration
        selected = decoder._select_topk_density(memory, logits, anchors, density, 1)
        assert selected[0].item() == 10.0
        assert torch.isfinite(selected[2]).all()
    decoder.query_select_method = 'one2many'
    assert decoder._select_topk_density(memory, logits, anchors, density, 1)[0].item() == 10.0
    decoder.query_select_method = 'agnostic'
    assert decoder._select_topk_density(memory, logits, anchors, density, 1)[0].item() == 10.0
