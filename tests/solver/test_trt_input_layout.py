import ctypes
from types import SimpleNamespace

import pytest
import torch


def test_trt_input_is_contiguous_before_binding():
    pytest.importorskip("tensorrt")
    from tools.inference.detect.trt_inf import TRTInference

    image = torch.arange(12, dtype=torch.float32).reshape(1, 2, 2, 3).transpose(2, 3)
    assert not image.is_contiguous()

    class Context:
        def execute_v2(self, pointers):
            assert pointers[0] != image.data_ptr()
            bound = ctypes.cast(pointers[0], ctypes.POINTER(ctypes.c_float))
            assert [bound[i] for i in range(image.numel())] == image.contiguous().flatten().tolist()
            return True

    model = object.__new__(TRTInference)
    model.input_names = ["images"]
    model.output_names = []
    model.bindings = {"images": SimpleNamespace(shape=image.shape, data=image)}
    model.bindings_addr = {"images": 0}
    model.context = Context()
    assert model.run_torch({"images": image}) == {}
