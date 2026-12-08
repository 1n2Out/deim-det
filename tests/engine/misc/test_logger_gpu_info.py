import importlib


def test_metric_logger_uses_gpu_info_status(monkeypatch):
    logger_mod = importlib.import_module("engine.misc.logger")

    messages = []

    class FakeGPUInfo:
        def format_device_status(self, short=False):
            assert short is False
            return "gpu: fixed-status"

    monkeypatch.setattr(logger_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(logger_mod, "get_gpu_info", lambda: FakeGPUInfo(), raising=False)
    monkeypatch.setattr(logger_mod.logger, "info", lambda message: messages.append(str(message)))

    metric_logger = logger_mod.MetricLogger()
    list(metric_logger.log_every([object()], 1, "Epoch"))

    assert any("gpu: fixed-status" in message for message in messages)
    assert not any("max mem:" in message for message in messages)


def test_metric_logger_progress_uses_short_gpu_info_status(monkeypatch):
    logger_mod = importlib.import_module("engine.misc.logger")

    progress_instances = []

    class FakeGPUInfo:
        def format_device_status(self, short=False):
            return "short-gpu-status" if short else "long-gpu-status"

    class FakeTqdm:
        def __init__(self, iterable, *args, **kwargs):
            self.iterable = iterable
            self.postfixes = []
            progress_instances.append(self)

        def __iter__(self):
            return iter(self.iterable)

        def set_postfix(self, **kwargs):
            self.postfixes.append(kwargs)

    monkeypatch.setattr(logger_mod.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(logger_mod, "get_gpu_info", lambda: FakeGPUInfo(), raising=False)
    monkeypatch.setattr(logger_mod, "tqdm", FakeTqdm)
    monkeypatch.setattr(logger_mod.logger, "info", lambda message: None)

    metric_logger = logger_mod.MetricLogger_progress()
    list(metric_logger.log_every([object()], 1, "Epoch"))

    assert progress_instances[0].postfixes[0]["gpu"] == "short-gpu-status"
