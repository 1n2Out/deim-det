from types import SimpleNamespace

import torch
import torch.nn as nn

from engine.core import YAMLConfig
import engine.optim.amp as amp_utils
import engine.solver.det_engine as det_engine


class _TinyLoader:
    def __init__(self, batches):
        self._batches = batches
        self.dataset = SimpleNamespace(
            remap_mscoco_category=False,
            category2name={0: "obj"},
            label2category={0: 0},
        )

    def __iter__(self):
        return iter(self._batches)

    def __len__(self):
        return len(self._batches)


class _AutocastRecorder:
    current_enabled = None
    current_dtype = None
    enabled_dtypes = []

    def __init__(self, device_type, cache_enabled=True, enabled=True, dtype=None):
        self.enabled = enabled
        self.dtype = dtype

    def __enter__(self):
        type(self).current_enabled = self.enabled
        type(self).current_dtype = self.dtype
        if self.enabled:
            type(self).enabled_dtypes.append(self.dtype)
        return self

    def __exit__(self, exc_type, exc, tb):
        type(self).current_enabled = None
        type(self).current_dtype = None


class _FakeScaler:
    def __init__(self):
        self.steps = 0

    def scale(self, loss):
        return loss

    def unscale_(self, optimizer):
        pass

    def step(self, optimizer):
        self.steps += 1
        optimizer.step()

    def update(self):
        pass


class _NaNThenFiniteModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.forward_modes = []

    def forward(self, samples, targets=None):
        mode = "amp" if _AutocastRecorder.current_enabled else "fp32"
        self.forward_modes.append(mode)
        pred_boxes = torch.full((1, 4), float("nan")) if mode == "amp" else self.weight.expand(1, 4)
        pred_logits = torch.zeros(1, 4, device=pred_boxes.device, dtype=pred_boxes.dtype)
        return {"pred_boxes": pred_boxes, "pred_logits": pred_logits}


class _AlwaysNaNModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, samples, targets=None):
        return {
            "pred_boxes": torch.full((1, 4), float("nan")),
            "pred_logits": torch.zeros(1, 4),
        }


class _BoxCriterion(nn.Module):
    def forward(self, outputs, targets, **metas):
        return {"loss_box": outputs["pred_boxes"].sum()}


def test_is_bf16_supported_requires_native_cuda(monkeypatch):
    assert amp_utils.is_bf16_supported(torch.device("cpu")) is False

    monkeypatch.setattr(amp_utils.torch.cuda, "is_available", lambda: True)
    calls = []

    def _fake_is_bf16_supported(**kwargs):
        calls.append(kwargs)
        return True

    monkeypatch.setattr(amp_utils.torch.cuda, "is_bf16_supported", _fake_is_bf16_supported)

    assert amp_utils.is_bf16_supported(torch.device("cuda")) is True
    assert calls == [{"including_emulation": False}]


class _FiniteModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, samples, targets=None):
        pred_boxes = self.weight.expand(1, 4)
        return {
            "pred_boxes": pred_boxes,
            "pred_logits": torch.zeros_like(pred_boxes),
        }


def test_train_one_epoch_amp_nan_requests_epoch_fp32_retry(monkeypatch):
    monkeypatch.setattr(det_engine.torch, "autocast", _AutocastRecorder)
    monkeypatch.setattr(det_engine, "_plot_training_modalities", lambda *args, **kwargs: None)
    monkeypatch.setattr(det_engine.dist_utils, "reduce_dict", lambda loss_dict: loss_dict)

    batches = [
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}]),
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}]),
    ]
    loader = _TinyLoader(batches)
    model = _NaNThenFiniteModel()
    criterion = _BoxCriterion()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = _FakeScaler()

    train_stats = det_engine.train_one_epoch(
        False,
        None,
        model,
        criterion,
        loader,
        optimizer,
        torch.device("cpu"),
        epoch=0,
        scaler=scaler,
        plot_train_batch_freq=1000,
        use_amp_fallback_fp32=True,
    )

    assert train_stats["_amp_epoch_failed"] is True
    assert train_stats["_failed_step"] == 0
    assert "pred_boxes" in train_stats["_failed_reason"]
    assert model.forward_modes == ["amp"]
    assert scaler.steps == 0


def test_train_one_epoch_force_fp32_raises_on_nonfinite_outputs(monkeypatch):
    monkeypatch.setattr(det_engine, "_plot_training_modalities", lambda *args, **kwargs: None)

    batches = [
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}]),
    ]
    loader = _TinyLoader(batches)
    model = _AlwaysNaNModel()
    criterion = _BoxCriterion()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    try:
        det_engine.train_one_epoch(
            False,
            None,
            model,
            criterion,
            loader,
            optimizer,
            torch.device("cpu"),
            epoch=0,
            force_fp32=True,
            plot_train_batch_freq=1000,
            use_amp_fallback_fp32=False,
        )
    except RuntimeError as exc:
        assert "Non-finite" in str(exc)
    else:
        raise AssertionError("force_fp32 training should fail instead of requesting AMP fallback")


def test_first_nonfinite_floating_buffer_reports_bad_buffer_and_ignores_decoder_anchors():
    model = nn.Module()
    model.register_buffer("bad_running_mean", torch.tensor([1.0, float("nan")]))

    assert det_engine._first_nonfinite_floating_buffer(model) == "bad_running_mean"

    model = nn.Module()
    model.decoder = nn.Module()
    model.decoder.register_buffer("anchors", torch.tensor([float("inf")]))

    assert det_engine._first_nonfinite_floating_buffer(model) is None


def test_train_one_epoch_raises_without_fallback(monkeypatch):
    monkeypatch.setattr(det_engine.torch, "autocast", _AutocastRecorder)
    monkeypatch.setattr(det_engine, "_plot_training_modalities", lambda *args, **kwargs: None)

    batches = [
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}]),
    ]
    loader = _TinyLoader(batches)
    model = _NaNThenFiniteModel()
    criterion = _BoxCriterion()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    try:
        det_engine.train_one_epoch(
            False,
            None,
            model,
            criterion,
            loader,
            optimizer,
            torch.device("cpu"),
            epoch=0,
            scaler=_FakeScaler(),
            plot_train_batch_freq=1000,
            use_amp_fallback_fp32=False,
        )
    except RuntimeError as exc:
        assert "Non-finite" in str(exc)
    else:
        raise AssertionError("training should fail when AMP fallback is disabled")

    assert model.forward_modes == ["amp"]


def test_train_one_epoch_bf16_uses_autocast_without_grad_scaler(monkeypatch):
    monkeypatch.setattr(det_engine.torch, "autocast", _AutocastRecorder)
    monkeypatch.setattr(det_engine, "_plot_training_modalities", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        det_engine.dist_utils,
        "reduce_dict",
        lambda loss_dict: {key: value.detach() for key, value in loss_dict.items()},
    )

    batches = [
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}]),
    ]
    model = _FiniteModel()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    train_stats = det_engine.train_one_epoch(
        False,
        None,
        model,
        _BoxCriterion(),
        _TinyLoader(batches),
        optimizer,
        torch.device("cpu"),
        epoch=0,
        amp_enabled=True,
        amp_dtype=torch.bfloat16,
        scaler=None,
        plot_train_batch_freq=1000,
    )

    assert "loss" in train_stats
    assert _AutocastRecorder.enabled_dtypes[-1] is torch.bfloat16


def test_yaml_config_amp_fallback_enables_amp(tmp_path):
    config_path = tmp_path / "amp_fallback.yml"
    config_path.write_text(
        "\n".join(
            [
                "task: detection",
                "use_amp: false",
                "use_amp_fallback_fp32: true",
            ]
        )
    )

    cfg = YAMLConfig(str(config_path))

    assert cfg.use_amp_fallback_fp32 is True
    assert cfg.use_amp is True
    assert cfg.yaml_cfg["use_amp"] is True
