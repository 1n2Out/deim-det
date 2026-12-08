import torch

from engine.deim.deimv2_decoder import DEIMV2Transformer
from engine.ovdeim.ovdeimev2_decoder import OVDEIMV2Transformer


def _decoder_kwargs():
    return dict(
        num_classes=3,
        hidden_dim=32,
        num_queries=5,
        feat_channels=[32, 32],
        feat_strides=[8, 16],
        num_levels=2,
        num_points=[2, 2],
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        num_denoising=0,
        aux_loss=True,
        reg_max=8,
        mgsa_groups=1,
        o2m_t=True,
        num_queries_o2m=7,
    )


def _features():
    return [torch.randn(2, 32, 8, 8), torch.randn(2, 32, 4, 4)]


def test_deimv2_mgsa_o2m_t_train_and_deploy():
    decoder = DEIMV2Transformer(**_decoder_kwargs())
    decoder.train()
    outputs = decoder(_features())

    assert outputs["mgsa_outputs"][0]["pred_logits"].shape == (2, 5, 3)
    assert outputs["o2m_t_outputs"]["pred_logits"].shape == (2, 7, 3)

    decoder.eval().convert_to_deploy()
    assert decoder.mgsa_groups == 0
    assert decoder.o2m_t is False
    assert decoder.map_memory is None
    assert not decoder.extra_enc_output
    assert not any(name.startswith("extra_enc_") or name.startswith("map_memory") for name in decoder.state_dict())
    assert decoder(_features())["pred_logits"].shape == (2, 5, 3)


def test_ovdeimv2_mgsa_o2m_t_train_and_deploy():
    decoder = OVDEIMV2Transformer(**_decoder_kwargs())
    text_feats = torch.randn(2, 3, 32)
    decoder.train()
    outputs = decoder(_features(), text_feats=text_feats)

    assert outputs["mgsa_outputs"][0]["pred_logits"].shape == (2, 5, 3)
    assert outputs["o2m_t_outputs"]["pred_logits"].shape == (2, 7, 3)

    decoder.eval().convert_to_deploy()
    assert decoder.mgsa_groups == 0
    assert decoder.o2m_t is False
    assert decoder.map_memory is None
    assert not decoder.extra_enc_output
    assert not any(name.startswith("extra_enc_") or name.startswith("map_memory") for name in decoder.state_dict())
    assert decoder(_features(), text_feats=text_feats)["pred_logits"].shape == (2, 5, 3)
