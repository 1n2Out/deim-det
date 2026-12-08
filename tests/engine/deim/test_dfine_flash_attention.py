import pytest
import torch
import torch.nn as nn

from engine.misc import flash_attention
from engine.misc.flash_attention import FlashSelfAttention


def _copy_multihead_state(embed_dim=32, num_heads=4):
    torch.manual_seed(0)
    reference = nn.MultiheadAttention(embed_dim, num_heads, dropout=0.0, batch_first=True).eval()
    candidate = FlashSelfAttention(embed_dim, num_heads, dropout=0.0, batch_first=True).eval()
    candidate.load_state_dict(reference.state_dict(), strict=True)
    return reference, candidate


def test_flash_self_attention_loads_multihead_attention_state_dict_strict():
    reference = nn.MultiheadAttention(64, 4, dropout=0.0, batch_first=True)
    candidate = FlashSelfAttention(64, 4, dropout=0.0, batch_first=True)

    assert set(candidate.state_dict()) == set(reference.state_dict())
    candidate.load_state_dict(reference.state_dict(), strict=True)


def test_flash_self_attention_cpu_fallback_matches_multihead_attention_without_masks():
    reference, candidate = _copy_multihead_state()
    query = torch.randn(2, 5, 32)

    with torch.no_grad():
        expected, _ = reference(query, query, query, need_weights=False)
        actual, weights = candidate(query, query, query, need_weights=False)

    assert weights is None
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_flash_self_attention_bool_attn_mask_matches_multihead_attention_semantics():
    reference, candidate = _copy_multihead_state()
    query = torch.randn(2, 5, 32)
    attn_mask = torch.zeros(5, 5, dtype=torch.bool)
    attn_mask[:, -1] = True

    with torch.no_grad():
        expected, _ = reference(query, query, query, attn_mask=attn_mask, need_weights=False)
        actual, weights = candidate(query, query, query, attn_mask=attn_mask, need_weights=False)

    assert weights is None
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_flash_self_attention_3d_bool_attn_mask_matches_multihead_attention_semantics():
    reference, candidate = _copy_multihead_state()
    batch, seq_len, embed_dim, num_heads = 2, 5, 32, 4
    query = torch.randn(batch, seq_len, embed_dim)
    attn_mask = torch.zeros(batch * num_heads, seq_len, seq_len, dtype=torch.bool)
    attn_mask[:, :, -1] = True
    attn_mask[1::2, 0, 1] = True

    with torch.no_grad():
        expected, _ = reference(query, query, query, attn_mask=attn_mask, need_weights=False)
        actual, weights = candidate(query, query, query, attn_mask=attn_mask, need_weights=False)

    assert weights is None
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


def test_flash_self_attention_key_padding_mask_matches_multihead_attention_semantics():
    reference, candidate = _copy_multihead_state()
    query = torch.randn(2, 5, 32)
    key_padding_mask = torch.tensor(
        [
            [False, False, False, False, True],
            [False, True, False, False, False],
        ]
    )

    with torch.no_grad():
        expected, _ = reference(
            query,
            query,
            query,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        actual, weights = candidate(
            query,
            query,
            query,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )

    assert weights is None
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for flash path selection")
def test_flash_path_is_selected_automatically_when_supported(monkeypatch):
    calls = []

    def fake_flash_attn_func(q, k, v, dropout_p=0.0, causal=False):
        calls.append((q.shape, k.shape, v.shape, dropout_p, causal))
        return torch.zeros_like(q)

    monkeypatch.setattr(flash_attention, "flash_attn_func", fake_flash_attn_func)

    module = FlashSelfAttention(32, 4, dropout=0.0, batch_first=True, device="cuda", dtype=torch.float16).eval()
    query = torch.randn(2, 5, 32, device="cuda", dtype=torch.float16)

    with torch.no_grad():
        output, weights = module(query, query, query, need_weights=False)

    assert calls
    assert output.shape == query.shape
    assert output.dtype == query.dtype
    assert weights is None


def test_transformer_decoder_layer_ignores_legacy_flash_flag_and_uses_shared_module():
    from engine.deim.dfine_decoder import TransformerDecoderLayer

    default_layer = TransformerDecoderLayer()
    legacy_false_layer = TransformerDecoderLayer(use_flash_self_attn=False)

    assert isinstance(default_layer.self_attn, FlashSelfAttention)
    assert isinstance(legacy_false_layer.self_attn, FlashSelfAttention)


@pytest.mark.parametrize(
    "factory",
    [
        pytest.param(
            lambda: __import__("engine.deim.dfine_decoder", fromlist=["TransformerDecoderLayer"])
            .TransformerDecoderLayer()
            .self_attn,
            id="dfine_decoder_layer",
        ),
        pytest.param(
            lambda: __import__("engine.deim.deimv2_decoder", fromlist=["TransformerDecoderLayer"])
            .TransformerDecoderLayer()
            .self_attn,
            id="deimv2_decoder_layer",
        ),
        pytest.param(
            lambda: __import__("engine.deim.rtdetrv2_decoder", fromlist=["TransformerDecoderLayer"])
            .TransformerDecoderLayer()
            .self_attn,
            id="rtdetrv2_decoder_layer",
        ),
        pytest.param(
            lambda: __import__("engine.deim.dq_dfine_decoder", fromlist=["DensityGuidedAttention"])
            .DensityGuidedAttention(64, num_heads=4)
            .attn,
            id="density_guided_attention",
        ),
        pytest.param(
            lambda: __import__("engine.deim.hybrid_encoder", fromlist=["TransformerEncoderLayer"])
            .TransformerEncoderLayer(64, 4)
            .self_attn,
            id="hybrid_encoder_layer",
        ),
        pytest.param(
            lambda: __import__("engine.deim.hybrid_encoder", fromlist=["TransformerEncoderBlock"])
            .TransformerEncoderBlock(64, 4)
            .self_attn,
            id="hybrid_encoder_block",
        ),
        pytest.param(
            lambda: __import__("engine.deim.hybrid_encoder_deimv2", fromlist=["TransformerEncoderLayer"])
            .TransformerEncoderLayer(64, 4)
            .self_attn,
            id="hybrid_encoder_deimv2_layer",
        ),
        pytest.param(
            lambda: __import__("engine.obbdeim.decoder", fromlist=["TransformerDecoderLayer"])
            .TransformerDecoderLayer()
            .self_attn,
            id="obb_rtdetr_decoder_layer",
        ),
        pytest.param(
            lambda: __import__("engine.obbdeim.decoder", fromlist=["OBBDFINETransformerDecoderLayer"])
            .OBBDFINETransformerDecoderLayer()
            .self_attn,
            id="obb_dfine_decoder_layer",
        ),
    ],
)
def test_self_attention_call_sites_use_shared_flash_self_attention(factory):
    assert isinstance(factory(), FlashSelfAttention)
