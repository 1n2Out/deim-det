import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.obbdeim.evaluator import OBBEvaluator


def test_obb_evaluator_collects_predictions_without_coco_eval_bbox_contract():
    evaluator = OBBEvaluator(metrics=["yolo_obb"])
    evaluator.cleanup()
    evaluator.update(
        {
            1: {
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[10.0, 12.0, 4.0, 3.0, 0.2]]),
            }
        },
        targets=[
            {
                "image_id": torch.tensor([1]),
                "labels": torch.tensor([0]),
                "boxes": torch.tensor([[10.0, 12.0, 4.0, 3.0, 0.2]]),
            }
        ],
    )

    assert 1 in evaluator.predictions
    assert 1 in evaluator.targets


def test_obb_evaluator_uses_configured_category_names_in_coco_inputs():
    evaluator = OBBEvaluator(metrics=["coco_obb"], num_classes=2, category2name={0: "plane", 1: "ship"})
    evaluator.update(
        {
            1: {
                "labels": torch.tensor([1]),
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[50.0, 50.0, 20.0, 10.0, 0.0]]),
            }
        },
        targets=[
            {
                "image_id": torch.tensor([1]),
                "labels": torch.tensor([1]),
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
                "orig_size": torch.tensor([100.0, 100.0]),
            }
        ],
    )

    coco_gt, coco_dt, _, _ = evaluator._build_coco_inputs()

    assert coco_gt.dataset["categories"] == [
        {"id": 1, "name": "plane"},
        {"id": 2, "name": "ship"},
    ]
    assert coco_dt.dataset["categories"] == coco_gt.dataset["categories"]


def test_obb_evaluator_coco_obb_builds_inputs_without_metric_stats():
    evaluator = OBBEvaluator(metrics=["coco_obb"], num_classes=1)
    evaluator.update(
        {
            1: {
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[50.0, 50.0, 20.0, 10.0, 0.0]]),
            }
        },
        targets=[
            {
                "image_id": torch.tensor([1]),
                "labels": torch.tensor([0]),
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
                "orig_size": torch.tensor([100.0, 100.0]),
            }
        ],
    )

    evaluator.accumulate()
    stats = evaluator.summarize()

    assert "coco_eval_obb_error" not in stats
    assert "coco_eval_obb" not in stats
    assert len(evaluator.coco_pred_json) == 1
    assert evaluator.cocoGt is not None


def test_obb_evaluator_runs_yolo_obb_from_coco_inputs():
    evaluator = OBBEvaluator(metrics=["yolo_obb"], num_classes=1)
    evaluator.update(
        {
            1: {
                "labels": torch.tensor([0]),
                "scores": torch.tensor([0.9]),
                "boxes": torch.tensor([[50.0, 50.0, 20.0, 10.0, 0.0]]),
            }
        },
        targets=[
            {
                "image_id": torch.tensor([1]),
                "labels": torch.tensor([0]),
                "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.0]]),
                "orig_size": torch.tensor([100.0, 100.0]),
            }
        ],
    )

    evaluator.accumulate()
    stats = evaluator.summarize()

    assert "yolo_eval_obb_error" not in stats
    assert "yolo_eval_obb" in stats
    assert stats["yolo_eval_obb"][1] > 0.99
