import importlib
import json
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _load_module():
    sys.modules.pop("tools.ov.build_siglip2_text_cache", None)
    return importlib.import_module("tools.ov.build_siglip2_text_cache")


class FakeTokenizer:
    def __call__(self, texts, **kwargs):
        assert texts in (
            ["a photo of a cat", "a photo of a dog"],
            ["a photo of a plane", "a photo of a ship"],
        )
        assert kwargs["padding"] == "max_length"
        assert kwargs["truncation"] is True
        assert kwargs["max_length"] == 64
        assert kwargs["return_tensors"] == "pt"
        return {
            "input_ids": torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.int64),
            "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.int64),
        }


class FakeEncoder(torch.nn.Module):
    def forward(self, input_ids, attention_mask):
        return torch.stack(
            [input_ids.float().sum(dim=1), attention_mask.float().sum(dim=1)],
            dim=1,
        )


def _write_fake_ts(path: Path) -> None:
    torch.jit.script(FakeEncoder()).save(str(path))


def test_build_text_cache_saves_normalized_siglip2_features(tmp_path, monkeypatch):
    module = _load_module()
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(
        json.dumps(
            {
                "categories": [
                    {"id": 2, "name": "dog"},
                    {"id": 1, "name": "cat"},
                ]
            }
        )
    )
    monkeypatch.setattr(module, "resolve_tokenizer", lambda _: FakeTokenizer())
    model_path = tmp_path / "fake.ts"
    _write_fake_ts(model_path)
    tokenizer_path = tmp_path / "tok"
    tokenizer_path.mkdir()

    out_path = tmp_path / "cache.pth"
    module.build_text_cache(
        ann_path=ann_path,
        out_path=out_path,
        prompt_template="a photo of a {}",
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        device="cpu",
    )

    saved = torch.load(out_path)
    assert set(saved.keys()) == {"text_feats", "prompts", "categories", "prompt_template"}
    assert saved["text_feats"].shape == (2, 2)
    expected = torch.nn.functional.normalize(torch.tensor([[3.0, 2.0], [12.0, 3.0]]), p=2, dim=-1)
    torch.testing.assert_close(saved["text_feats"], expected)
    assert saved["prompts"] == ["a photo of a cat", "a photo of a dog"]
    assert saved["categories"] == ["cat", "dog"]
    assert saved["prompt_template"] == "a photo of a {}"


def test_build_text_cache_accepts_obb_data_yaml(tmp_path, monkeypatch):
    module = _load_module()
    ann_path = tmp_path / "data.yaml"
    ann_path.write_text("names: [plane, ship]\n", encoding="utf-8")
    monkeypatch.setattr(module, "resolve_tokenizer", lambda _: FakeTokenizer())
    model_path = tmp_path / "fake.ts"
    _write_fake_ts(model_path)
    tokenizer_path = tmp_path / "tok"
    tokenizer_path.mkdir()

    out_path = tmp_path / "cache.pth"
    module.build_text_cache(
        ann_path=ann_path,
        out_path=out_path,
        prompt_template="a photo of a {}",
        model_path=model_path,
        tokenizer_path=tokenizer_path,
        device="cpu",
    )

    saved = torch.load(out_path)
    assert saved["prompts"] == ["a photo of a plane", "a photo of a ship"]
    assert saved["categories"] == ["plane", "ship"]


def test_missing_model_path_raises_without_hf_download(tmp_path, monkeypatch):
    module = _load_module()
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps({"categories": [{"id": 1, "name": "cat"}]}))
    tokenizer_path = tmp_path / "tok"
    tokenizer_path.mkdir()

    def boom(*args, **kwargs):
        raise AssertionError("cache script must not call Hugging Face from_pretrained")

    monkeypatch.setattr(module, "resolve_tokenizer", boom)

    with pytest.raises(FileNotFoundError, match="text-encoder 模型权重"):
        module.build_text_cache(
            ann_path=ann_path,
            out_path=tmp_path / "cache.pth",
            prompt_template="a photo of a {}",
            model_path=tmp_path / "missing.ts",
            tokenizer_path=tokenizer_path,
            device="cpu",
        )


def test_missing_tokenizer_path_raises(tmp_path):
    module = _load_module()
    ann_path = tmp_path / "ann.json"
    ann_path.write_text(json.dumps({"categories": [{"id": 1, "name": "cat"}]}))
    model_path = tmp_path / "fake.ts"
    _write_fake_ts(model_path)

    with pytest.raises(FileNotFoundError, match="tokenizer"):
        module.build_text_cache(
            ann_path=ann_path,
            out_path=tmp_path / "cache.pth",
            prompt_template="a photo of a {}",
            model_path=model_path,
            tokenizer_path=tmp_path / "missing-tok",
            device="cpu",
        )


def test_resolve_tokenizer_loads_local_files_only(monkeypatch):
    module = _load_module()
    calls = []

    class FakeHFTokenizer:
        @classmethod
        def from_pretrained(cls, tokenizer_path, **kwargs):
            calls.append((str(tokenizer_path), kwargs))
            return cls()

        def __call__(self, texts, **kwargs):
            return {
                "input_ids": torch.tensor([[1, 2, 3]], dtype=torch.int64),
                "attention_mask": torch.tensor([[1, 1, 1]], dtype=torch.int64),
            }

    monkeypatch.setattr(module, "AutoTokenizer", FakeHFTokenizer)

    tokenizer = module.resolve_tokenizer("weight/text-encoder/siglip2-base-patch16-224")
    encoded = tokenizer(["a photo of a cat"], padding="max_length", truncation=True, max_length=64, return_tensors="pt")
    assert torch.equal(encoded["input_ids"], torch.tensor([[1, 2, 3]], dtype=torch.int64))
    assert calls == [
        (
            "weight/text-encoder/siglip2-base-patch16-224",
            {"local_files_only": True},
        )
    ]
