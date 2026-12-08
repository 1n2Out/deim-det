import sys
import types
from types import SimpleNamespace

from engine.core import YAMLConfig
from engine.solver.det_solver import DetSolver


class _FakeRun:
    def __init__(self, run_id):
        self.id = run_id


class _FakeSwanLabModule(types.ModuleType):
    def __init__(self):
        super().__init__("swanlab")
        self.init_calls = []
        self.logs = []
        self.finished = False
        self.run = _FakeRun("new-run-id")

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        return self.run

    def log(self, payload, step=None):
        self.logs.append((dict(payload), step))

    def finish(self):
        self.finished = True


def _build_solver(yaml_cfg=None):
    cfg = SimpleNamespace(
        yaml_cfg=yaml_cfg or {},
        use_swanlab=bool((yaml_cfg or {}).get("use_swanlab", False)),
        swanlab_project=(yaml_cfg or {}).get("swanlab_project", "DEIM"),
        swanlab_run_name=(yaml_cfg or {}).get("swanlab_run_name", None),
        swanlab_mode=(yaml_cfg or {}).get("swanlab_mode", "cloud"),
        output_dir="outputs/test",
    )
    solver = DetSolver(cfg)
    solver.output_dir = "outputs/test"
    return solver


def test_yaml_config_swanlab_defaults_to_cloud(tmp_path):
    config_path = tmp_path / "swanlab.yml"
    config_path.write_text(
        "\n".join(
            [
                "task: detection",
                "use_swanlab: true",
            ]
        )
    )

    cfg = YAMLConfig(str(config_path))

    assert cfg.use_swanlab is True
    assert cfg.swanlab_project == "DEIM"
    assert cfg.swanlab_mode == "cloud"


def test_build_swanlab_initializes_main_process_with_cloud_mode(monkeypatch):
    fake_swanlab = _FakeSwanLabModule()
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)
    monkeypatch.setattr("engine.solver.det_solver.dist_utils.is_main_process", lambda: True)

    solver = _build_solver(
        {
            "use_swanlab": True,
            "swanlab_project": "DEIM-Test",
            "swanlab_run_name": "run-a",
            "swanlab_mode": "cloud",
        }
    )

    swanlab = solver._build_swanlab("{}", n_parameters=123, model_stats="model stats")

    assert swanlab is fake_swanlab
    assert solver.swanlab_run_id == "new-run-id"
    assert fake_swanlab.init_calls == [
        {
            "project": "DEIM-Test",
            "name": "run-a",
            "id": None,
            "resume": None,
            "mode": "cloud",
            "config": {
                "cfg": {},
                "n_parameters": 123,
                "model_stats": "model stats",
                "output_dir": "outputs/test",
            },
        }
    ]


def test_build_swanlab_resumes_existing_run_id(monkeypatch):
    fake_swanlab = _FakeSwanLabModule()
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)
    monkeypatch.setattr("engine.solver.det_solver.dist_utils.is_main_process", lambda: True)

    solver = _build_solver({"use_swanlab": True})
    solver.swanlab_run_id = "old-run-id"

    solver._build_swanlab("{}", n_parameters=1, model_stats="")

    assert fake_swanlab.init_calls[0]["id"] == "old-run-id"
    assert fake_swanlab.init_calls[0]["resume"] == "must"


def test_build_swanlab_skips_non_main_process(monkeypatch):
    fake_swanlab = _FakeSwanLabModule()
    monkeypatch.setitem(sys.modules, "swanlab", fake_swanlab)
    monkeypatch.setattr("engine.solver.det_solver.dist_utils.is_main_process", lambda: False)

    solver = _build_solver({"use_swanlab": True})

    assert solver._build_swanlab("{}", n_parameters=1, model_stats="") is None
    assert fake_swanlab.init_calls == []


def test_swanlab_run_id_roundtrip_in_state_dict(monkeypatch):
    solver = _build_solver({"use_swanlab": True})
    solver.swanlab_run_id = "run-123"
    monkeypatch.setattr("engine.solver.det_solver.BaseSolver.state_dict", lambda self: {"dummy": 1})
    monkeypatch.setattr("engine.solver.det_solver.BaseSolver.load_state_dict", lambda self, state: None)

    state = solver.state_dict()

    restored = _build_solver({"use_swanlab": True})
    restored.load_state_dict(state)

    assert state["swanlab_run_id"] == "run-123"
    assert restored.swanlab_run_id == "run-123"


def test_log_swanlab_epoch_flattens_train_and_coco_metrics():
    solver = _build_solver({"use_swanlab": True})
    fake_swanlab = _FakeSwanLabModule()
    solver.swanlab = fake_swanlab

    solver._log_swanlab_epoch(
        {
            "train_loss": 1.2,
            "test_coco_eval_bbox": [0.1, 0.2],
            "epoch": 3,
            "n_parameters": 42,
        },
        epoch=3,
    )

    assert fake_swanlab.logs == [
        (
            {
                "epoch/loss/train_loss": 1.2,
                "epoch/metric/test_coco_eval_bbox_ap": 0.1,
                "epoch/metric/test_coco_eval_bbox_ap50": 0.2,
                "epoch/meta/epoch": 3,
                "epoch/meta/n_parameters": 42,
            },
            3,
        )
    ]
