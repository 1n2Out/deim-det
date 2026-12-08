from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from tools.inference.mutilmodality.torch_inf import (
    build_multimodal_sample,
    iter_multimodal_inputs,
    load_npy_tensor,
    process_image,
)


def test_iter_multimodal_inputs_pairs_rgb_directory_by_stem(tmp_path):
    rgb_dir = tmp_path / "rgb"
    npy_dir = tmp_path / "npy"
    rgb_dir.mkdir()
    npy_dir.mkdir()

    (rgb_dir / "b.png").touch()
    (rgb_dir / "a.jpg").touch()
    (rgb_dir / "ignore.txt").touch()
    (npy_dir / "a.npy").touch()
    (npy_dir / "b.npz").touch()

    pairs = iter_multimodal_inputs(rgb_dir, npy_dir)

    assert pairs == [
        (rgb_dir / "a.jpg", npy_dir / "a.npy"),
        (rgb_dir / "b.png", npy_dir / "b.npz"),
    ]


def test_iter_multimodal_inputs_resolves_single_rgb_from_npy_directory(tmp_path):
    rgb_path = tmp_path / "frame.jpeg"
    npy_dir = tmp_path / "npy"
    rgb_path.touch()
    npy_dir.mkdir()
    (npy_dir / "frame.npz").touch()

    assert iter_multimodal_inputs(rgb_path, npy_dir) == [(rgb_path, npy_dir / "frame.npz")]


def test_iter_multimodal_inputs_allows_explicit_single_file_pair(tmp_path):
    rgb_path = tmp_path / "rgb.bmp"
    npy_path = tmp_path / "thermal.npy"
    rgb_path.touch()
    npy_path.touch()

    assert iter_multimodal_inputs(rgb_path, npy_path) == [(rgb_path, npy_path)]


def test_iter_multimodal_inputs_rejects_rgb_directory_with_single_npy_file(tmp_path):
    rgb_dir = tmp_path / "rgb"
    npy_path = tmp_path / "thermal.npy"
    rgb_dir.mkdir()
    (rgb_dir / "a.jpg").touch()
    npy_path.touch()

    with pytest.raises(ValueError, match="directory"):
        iter_multimodal_inputs(rgb_dir, npy_path)


def test_iter_multimodal_inputs_raises_for_missing_modality_file(tmp_path):
    rgb_path = tmp_path / "frame.jpg"
    npy_dir = tmp_path / "npy"
    rgb_path.touch()
    npy_dir.mkdir()

    with pytest.raises(FileNotFoundError, match="frame.npy"):
        iter_multimodal_inputs(rgb_path, npy_dir)


def test_load_npy_tensor_accepts_npz_single_custom_key(tmp_path):
    npz_path = tmp_path / "thermal.npz"
    array = np.arange(12, dtype=np.float32).reshape(1, 3, 4)
    np.savez(npz_path, thermal=array)

    tensor = load_npy_tensor(npz_path)

    assert tensor.shape == (1, 3, 4)
    assert torch.equal(tensor, torch.from_numpy(array))


def test_load_npy_tensor_accepts_hwc_single_channel_npy(tmp_path):
    npy_path = tmp_path / "thermal.npy"
    array = np.arange(12, dtype=np.float32).reshape(3, 4, 1)
    np.save(npy_path, array)

    tensor = load_npy_tensor(npy_path)

    assert tensor.shape == (1, 3, 4)
    assert torch.equal(tensor, torch.from_numpy(array[..., 0]).unsqueeze(0))


def test_iter_multimodal_inputs_pairs_png_directory_by_stem(tmp_path):
    rgb_dir = tmp_path / "rgb"
    png_dir = tmp_path / "modality"
    rgb_dir.mkdir()
    png_dir.mkdir()

    (rgb_dir / "b.jpg").touch()
    (rgb_dir / "a.jpg").touch()
    (png_dir / "a.png").touch()
    (png_dir / "b.png").touch()

    pairs = iter_multimodal_inputs(rgb_dir, png_dir, modality_format="image")

    assert pairs == [
        (rgb_dir / "a.jpg", png_dir / "a.png"),
        (rgb_dir / "b.jpg", png_dir / "b.png"),
    ]


def test_build_multimodal_sample_accepts_png_modality(tmp_path):
    rgb_path = tmp_path / "frame.jpg"
    png_path = tmp_path / "frame.png"
    Image.fromarray(np.full((4, 6, 3), 120, dtype=np.uint8)).save(rgb_path)
    Image.fromarray(np.arange(24, dtype=np.uint8).reshape(4, 6)).save(png_path)

    image, sample, orig_size = build_multimodal_sample(rgb_path, png_path, torch.device("cpu"), modality_format="image")

    assert image.size == (6, 4)
    assert orig_size.tolist() == [[6, 4]]
    assert sample["rgb"].shape == (1, 3, 640, 640)
    assert sample["npy"].shape == (1, 1, 640, 640)
    assert sample["npy"].min() >= 0
    assert sample["npy"].max() <= 1


def test_process_image_draws_obb_outputs(tmp_path):
    rgb_path = tmp_path / "frame.jpg"
    png_path = tmp_path / "frame.png"
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    Image.fromarray(np.full((20, 30, 3), 120, dtype=np.uint8)).save(rgb_path)
    Image.fromarray(np.full((20, 30), 80, dtype=np.uint8)).save(png_path)

    class OBBModel(torch.nn.Module):
        def forward(self, sample, orig_size):
            assert set(sample.keys()) == {"rgb", "npy"}
            assert orig_size.tolist() == [[30, 20]]
            labels = torch.tensor([[0]])
            boxes = torch.tensor([[[15.0, 10.0, 12.0, 6.0, 0.0]]])
            scores = torch.tensor([[0.95]])
            return labels, boxes, scores

    process_image(OBBModel(), torch.device("cpu"), rgb_path, png_path, output_dir, 0.2, "image")

    assert (output_dir / rgb_path.name).exists()


def test_process_image_draws_segmentation_outputs(tmp_path):
    rgb_path = tmp_path / "frame.jpg"
    npy_path = tmp_path / "frame.npy"
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    Image.fromarray(np.full((20, 30, 3), 120, dtype=np.uint8)).save(rgb_path)
    np.save(npy_path, np.full((20, 30), 80, dtype=np.float32))

    class SegModel(torch.nn.Module):
        def forward(self, sample, orig_size):
            assert set(sample.keys()) == {"rgb", "npy"}
            assert orig_size.tolist() == [[30, 20]]
            labels = torch.tensor([[0]])
            boxes = torch.tensor([[[5.0, 4.0, 20.0, 16.0]]])
            scores = torch.tensor([[0.95]])
            masks = torch.zeros(1, 1, 20, 30, dtype=torch.bool)
            masks[:, :, 4:16, 5:20] = True
            return labels, boxes, scores, masks

    process_image(SegModel(), torch.device("cpu"), rgb_path, npy_path, output_dir, 0.2, "npy")

    assert (output_dir / rgb_path.name).exists()
