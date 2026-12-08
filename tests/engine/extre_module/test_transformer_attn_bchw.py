import torch

from engine.extre_module.custom_nn.transformer.CBSA import CBSA
from engine.extre_module.custom_nn.transformer.EGSA import EfficientGlobalSA
from engine.extre_module.custom_nn.transformer.MSLA import MSLA
from engine.extre_module.custom_nn.transformer.MUA import MaskUnitAttention
from engine.extre_module.custom_nn.transformer.PolaLinearAttention import PolaLinearAttention


def test_report_failed_attention_modules_accept_bchw_inputs():
    x = torch.randn(1, 128, 20, 20)
    modules = [
        CBSA(128, num_heads=8),
        EfficientGlobalSA(128, heads=8),
        MSLA(128, num_heads=8),
        MaskUnitAttention(128, heads=8),
        PolaLinearAttention(128, hw=(20, 20), num_heads=8),
    ]

    for module in modules:
        module.eval()
        with torch.no_grad():
            y = module(x)
        assert y.shape == x.shape, module.__class__.__name__
