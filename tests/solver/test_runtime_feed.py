import numpy as np
import torch

from engine.solver.det_engine import build_runtime_input_feed, parse_runtime_outputs


def test_build_runtime_input_feed_single_rgb_for_onnx():
    samples = torch.zeros(1, 3, 640, 640)
    orig = torch.tensor([[640, 480]])
    feed = build_runtime_input_feed(["images", "orig_target_sizes"], samples, orig, for_onnx=True)
    assert set(feed) == {"images", "orig_target_sizes"}
    assert feed["images"].shape == (1, 3, 640, 640)
    assert isinstance(feed["images"], np.ndarray)
    assert feed["orig_target_sizes"].dtype == np.float32


def test_build_runtime_input_feed_multimodal_for_engine():
    samples = {"rgb": torch.zeros(1, 3, 640, 640), "npy": torch.zeros(1, 1, 640, 640)}
    orig = torch.tensor([[640, 480]])
    feed = build_runtime_input_feed(["rgb", "npy", "orig_target_sizes"], samples, orig, for_onnx=False)
    assert set(feed) == {"rgb", "npy", "orig_target_sizes"}
    assert torch.is_tensor(feed["npy"])
    assert feed["orig_target_sizes"].dtype == torch.float32


def test_parse_runtime_outputs_by_names():
    labels = np.zeros((1, 2), dtype=np.int64)
    boxes = np.zeros((1, 2, 4), dtype=np.float32)
    scores = np.ones((1, 2), dtype=np.float32)
    results = parse_runtime_outputs({"labels": labels, "boxes": boxes, "scores": scores})
    assert len(results) == 1
    assert set(results[0]) == {"labels", "boxes", "scores"}
