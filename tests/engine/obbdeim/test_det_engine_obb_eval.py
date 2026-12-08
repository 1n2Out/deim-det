from types import SimpleNamespace

import torch
import torch.nn as nn

import engine.solver.det_engine as det_engine


class _TinyLoader:
    def __init__(self):
        self.dataset = SimpleNamespace()
        self.batch_size = 1

    def __iter__(self):
        targets = [
            {
                "image_id": torch.tensor([1]),
                "orig_size": torch.tensor([16.0, 16.0]),
                "labels": torch.tensor([0]),
                "boxes": torch.tensor([[8.0, 8.0, 4.0, 2.0, 0.0]]),
            }
        ]
        return iter([(torch.ones(1, 3, 16, 16), targets)])

    def __len__(self):
        return 1


class _FakeModel(nn.Module):
    def forward(self, samples):
        return {
            "pred_logits": torch.tensor([[[10.0]]]),
            "pred_boxes": torch.tensor([[[0.5, 0.5, 0.25, 0.125, 0.0]]]),
        }


class _FakePostprocessor(nn.Module):
    def forward(self, outputs, orig_target_sizes, for_eval=False, resize_pad=None):
        return [
            {
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[8.0, 8.0, 4.0, 2.0, 0.0]]),
            }
        ]


class _FakeEvaluator:
    iou_types = ("obb",)

    def __init__(self):
        self.stats = {}
        self.updated_targets = None

    def cleanup(self):
        pass

    def update(self, res, targets=None):
        self.updated_targets = targets

    def synchronize_between_processes(self):
        pass

    def accumulate(self):
        self.stats["coco_eval_obb"] = [1.0] + [0.0] * 11

    def summarize(self):
        pass


def test_evaluate_accepts_non_coco_bbox_evaluator(monkeypatch):
    monkeypatch.setattr(det_engine.dist_utils, "is_main_process", lambda: True)
    evaluator = _FakeEvaluator()

    stats, returned = det_engine.evaluate(
        _FakeModel(),
        nn.Module(),
        _FakePostprocessor(),
        _TinyLoader(),
        evaluator,
        torch.device("cpu"),
    )

    assert returned is evaluator
    assert evaluator.updated_targets is not None
    assert stats["coco_eval_obb"][0] == 1.0


def test_evaluate_does_not_run_horizontal_yolo_metric_for_obb_evaluator(monkeypatch):
    monkeypatch.setattr(det_engine.dist_utils, "is_main_process", lambda: True)
    monkeypatch.setattr(
        det_engine,
        "get_yolo_det_metrice",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError("horizontal metric called")),
    )
    evaluator = _FakeEvaluator()
    evaluator.coco_eval = {}

    stats, returned = det_engine.evaluate(
        _FakeModel(),
        nn.Module(),
        _FakePostprocessor(),
        _TinyLoader(),
        evaluator,
        torch.device("cpu"),
        yolo_metrice=True,
    )

    assert returned is evaluator
    assert stats["coco_eval_obb"][0] == 1.0
