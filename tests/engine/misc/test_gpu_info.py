import builtins
import sys


def test_gpu_info_disables_nvml_when_pynvml_unavailable(monkeypatch):
    from engine.misc.gpu_info import GPUInfo

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pynvml":
            raise ImportError("pynvml missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    monkeypatch.setattr("torch.cuda.is_available", lambda: False)

    gpu_info = GPUInfo()

    assert gpu_info.nvml_available is False
    assert gpu_info.gpu_stats == []
    assert gpu_info.format_device_status() == "gpu: unavailable"


def test_gpu_info_formats_nvml_and_torch_memory(monkeypatch):
    from engine.misc.gpu_info import GPUInfo

    class FakeMemory:
        used = 9132 * 1024 * 1024
        total = 24564 * 1024 * 1024
        free = 15432 * 1024 * 1024

    class FakeUtil:
        gpu = 78

    class FakePynvml:
        NVML_TEMPERATURE_GPU = 0

        def __init__(self):
            self.shutdowns = 0

        def nvmlInit(self):
            pass

        def nvmlShutdown(self):
            self.shutdowns += 1

        def nvmlDeviceGetCount(self):
            return 1

        def nvmlDeviceGetHandleByIndex(self, index):
            return f"handle-{index}"

        def nvmlDeviceGetMemoryInfo(self, handle):
            return FakeMemory()

        def nvmlDeviceGetUtilizationRates(self, handle):
            return FakeUtil()

        def nvmlDeviceGetName(self, handle):
            return b"Fake GPU"

        def nvmlDeviceGetTemperature(self, handle, temp_type):
            return 62

        def nvmlDeviceGetPowerUsage(self, handle):
            return 310000

        def nvmlDeviceGetEnforcedPowerLimit(self, handle):
            return 450000

    fake_pynvml = FakePynvml()
    monkeypatch.setitem(sys.modules, "pynvml", fake_pynvml)
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.current_device", lambda: 0)
    monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda device=None: 9230 * 1024 * 1024)

    gpu_info = GPUInfo()

    assert gpu_info.get_device_stats()["name"] == "Fake GPU"
    assert gpu_info.get_device_stats()["utilization"] == 78
    assert gpu_info.format_device_status() == "gpu: 78% | vram: 9132/24564 MB"
    assert gpu_info.format_device_status(short=True) == "78% 9132/24564MB"
    assert "Fake GPU" in gpu_info.format_table()

    gpu_info.shutdown()
    gpu_info.shutdown()

    assert fake_pynvml.shutdowns == 1


def test_gpu_info_maps_visible_cuda_device_to_nvml_index(monkeypatch):
    from engine.misc.gpu_info import GPUInfo

    class FakeMemory:
        used = 1000 * 1024 * 1024
        total = 2000 * 1024 * 1024
        free = 1000 * 1024 * 1024

    class FakeUtil:
        gpu = 50

    class FakePynvml:
        NVML_TEMPERATURE_GPU = 0

        def nvmlInit(self):
            pass

        def nvmlShutdown(self):
            pass

        def nvmlDeviceGetCount(self):
            return 6

        def nvmlDeviceGetHandleByIndex(self, index):
            return index

        def nvmlDeviceGetMemoryInfo(self, handle):
            return FakeMemory()

        def nvmlDeviceGetUtilizationRates(self, handle):
            return FakeUtil()

        def nvmlDeviceGetName(self, handle):
            return f"GPU-{handle}".encode()

        def nvmlDeviceGetTemperature(self, handle, temp_type):
            return 60

        def nvmlDeviceGetPowerUsage(self, handle):
            return 100000

        def nvmlDeviceGetEnforcedPowerLimit(self, handle):
            return 200000

    monkeypatch.setitem(sys.modules, "pynvml", FakePynvml())
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,5")
    monkeypatch.setattr("torch.cuda.is_available", lambda: True)
    monkeypatch.setattr("torch.cuda.current_device", lambda: 1)
    monkeypatch.setattr("torch.cuda.max_memory_allocated", lambda device=None: 500 * 1024 * 1024)

    gpu_info = GPUInfo()

    assert gpu_info.get_device_stats()["index"] == 5
    assert gpu_info.get_device_stats()["name"] == "GPU-5"
