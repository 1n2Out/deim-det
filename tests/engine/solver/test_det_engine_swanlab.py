from types import SimpleNamespace

import torch
import torch.nn as nn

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


class _TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))

    def forward(self, samples, targets=None):
        return {
            "pred_boxes": self.weight.expand(1, 4),
            "pred_logits": self.weight.expand(1, 4),
        }


class _TinyCriterion(nn.Module):
    def forward(self, outputs, targets, **metas):
        return {
            "loss_box": outputs["pred_boxes"].sum(),
            "loss_cls": outputs["pred_logits"].sum() * 0.5,
        }


class _FakeSwanLab:
    def __init__(self):
        self.logs = []

    def log(self, payload, step=None):
        self.logs.append((dict(payload), step))


def test_train_one_epoch_logs_reduced_metrics_to_swanlab_every_ten_steps(monkeypatch):
    monkeypatch.setattr(det_engine, "_plot_training_modalities", lambda *args, **kwargs: None)
    monkeypatch.setattr(det_engine.dist_utils, "reduce_dict", lambda loss_dict: loss_dict)
    monkeypatch.setattr(det_engine.dist_utils, "is_main_process", lambda: True)

    batches = [
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}])
        for _ in range(11)
    ]
    loader = _TinyLoader(batches)
    model = _TinyModel()
    criterion = _TinyCriterion()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    swanlab = _FakeSwanLab()

    det_engine.train_one_epoch(
        False,
        None,
        model,
        criterion,
        loader,
        optimizer,
        torch.device("cpu"),
        epoch=0,
        plot_train_batch_freq=1000,
        swanlab=swanlab,
    )

    assert len(swanlab.logs) == 2
    first_payload, first_step = swanlab.logs[0]
    second_payload, second_step = swanlab.logs[1]

    assert first_step == 0
    assert second_step == 10
    assert "train/loss/total" in first_payload
    assert "train/loss/loss_box" in first_payload
    assert "train/loss/loss_cls" in first_payload
    assert first_payload["train/lr/pg_0"] == 0.1
    assert first_payload["train/epoch"] == 0
    assert first_payload["train/step"] == 0


def test_train_one_epoch_skips_swanlab_logging_on_non_main_process(monkeypatch):
    monkeypatch.setattr(det_engine, "_plot_training_modalities", lambda *args, **kwargs: None)
    monkeypatch.setattr(det_engine.dist_utils, "reduce_dict", lambda loss_dict: loss_dict)
    monkeypatch.setattr(det_engine.dist_utils, "is_main_process", lambda: False)

    batches = [
        (torch.ones(1, 1), [{"boxes": torch.zeros(1, 4), "labels": torch.zeros(1, dtype=torch.long)}])
    ]
    loader = _TinyLoader(batches)
    model = _TinyModel()
    criterion = _TinyCriterion()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    swanlab = _FakeSwanLab()

    det_engine.train_one_epoch(
        False,
        None,
        model,
        criterion,
        loader,
        optimizer,
        torch.device("cpu"),
        epoch=0,
        plot_train_batch_freq=1000,
        swanlab=swanlab,
    )

    assert swanlab.logs == []
