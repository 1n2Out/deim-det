import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.dataset.convert_npz_depth_to_png import convert_directory


def test_convert_npz_depth_to_png_supports_limit_and_unique_keys(tmp_path):
    src = tmp_path / "depth"
    dst = tmp_path / "depth_png"
    src.mkdir()

    np.savez(src / "a.npz", arr_0=np.array([[0.0, 5.0], [10.0, 15.0]], dtype=np.float32))
    np.savez(src / "b.npz", depth=np.array([[4.0, 4.0], [4.0, 4.0]], dtype=np.float32))

    written = convert_directory(src, dst, limit=1, overwrite=False)

    assert written == [dst / "a.png"]
    assert (dst / "a.png").exists()
    assert not (dst / "b.png").exists()
    assert np.array(Image.open(dst / "a.png")).dtype == np.uint8


def test_convert_npz_depth_to_png_skips_existing_without_overwrite(tmp_path):
    src = tmp_path / "depth"
    dst = tmp_path / "depth_png"
    src.mkdir()
    dst.mkdir()

    np.savez(src / "a.npz", arr_0=np.array([[0.0, 10.0]], dtype=np.float32))
    Image.fromarray(np.zeros((1, 2), dtype=np.uint8)).save(dst / "a.png")

    written = convert_directory(src, dst, overwrite=False)

    assert written == []
