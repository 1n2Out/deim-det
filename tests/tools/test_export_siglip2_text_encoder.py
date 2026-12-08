import importlib
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_module():
    sys.modules.pop("tools.ov.export_siglip2_text_encoder", None)
    return importlib.import_module("tools.ov.export_siglip2_text_encoder")


class FakeSigLIP2TextEncoder(torch.nn.Module):
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        token_sum = input_ids.float().sum(dim=1, keepdim=True)
        mask_sum = attention_mask.float().sum(dim=1, keepdim=True)
        return (token_sum + mask_sum).expand(-1, 768)


def test_trace_and_save_fake_encoder_roundtrip(tmp_path):
    module = _load_module()
    encoder = FakeSigLIP2TextEncoder().eval()
    input_ids = torch.arange(2 * 64, dtype=torch.long).reshape(2, 64)
    attention_mask = torch.ones(2, 64, dtype=torch.long)
    out_path = tmp_path / "siglip2_fake.ts"

    module.trace_and_save(encoder, (input_ids, attention_mask), out_path)

    loaded = torch.jit.load(str(out_path), map_location="cpu")
    with torch.inference_mode():
        eager = encoder(input_ids, attention_mask)
        traced = loaded(input_ids, attention_mask)

    assert traced.shape == (2, 768)
    torch.testing.assert_close(eager, traced, atol=1e-4, rtol=0)


def test_trace_and_save_supports_batch_1_and_8(tmp_path):
    module = _load_module()
    encoder = FakeSigLIP2TextEncoder().eval()
    example_ids = torch.ones(2, 64, dtype=torch.long)
    example_mask = torch.ones(2, 64, dtype=torch.long)
    out_path = tmp_path / "siglip2_fake.ts"
    module.trace_and_save(encoder, (example_ids, example_mask), out_path)
    loaded = torch.jit.load(str(out_path), map_location="cpu")

    for batch in (1, 8):
        input_ids = torch.arange(batch * 64, dtype=torch.long).reshape(batch, 64)
        attention_mask = torch.ones(batch, 64, dtype=torch.long)
        with torch.inference_mode():
            eager = encoder(input_ids, attention_mask)
            traced = loaded(input_ids, attention_mask)
        assert traced.shape == (batch, 768)
        torch.testing.assert_close(eager, traced, atol=1e-4, rtol=0)


def test_assert_eager_matches_ts_rejects_large_diff(tmp_path):
    module = _load_module()

    class Drifted(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return torch.ones(input_ids.shape[0], 768)

    class Other(torch.nn.Module):
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return torch.zeros(input_ids.shape[0], 768)

    input_ids = torch.ones(2, 64, dtype=torch.long)
    attention_mask = torch.ones(2, 64, dtype=torch.long)
    ts_path = tmp_path / "other.ts"
    module.trace_and_save(Other().eval(), (input_ids, attention_mask), ts_path)
    loaded = torch.jit.load(str(ts_path), map_location="cpu")

    with pytest.raises(RuntimeError, match="max abs diff"):
        module.assert_eager_matches_ts(
            Drifted().eval(),
            loaded,
            (input_ids, attention_mask),
        )
