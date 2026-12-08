import sys
import json
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from engine.solver.det_solver import DetSolver


def _build_solver(tmp_path):
    cfg = SimpleNamespace()
    solver = DetSolver(cfg)
    solver.output_dir = tmp_path
    solver.train_dataloader = SimpleNamespace(
        collate_fn=SimpleNamespace(stop_epoch=5, ema_restart_decay=0.9999),
        dataset=SimpleNamespace(
            category2name={0: "obj"},
            remap_mscoco_category=False,
        ),
    )
    return solver


def _attach_train_rollback_state(solver):
    solver.self_lr_scheduler = False
    solver.lr_scheduler = None
    solver.model = object()
    solver.criterion = SimpleNamespace(
        set_epoch=lambda epoch: None,
        reset_model=lambda: None,
        set_model=lambda model: None,
    )
    solver.train_dataloader.set_epoch = lambda epoch: None
    solver.train_dataloader.sampler = SimpleNamespace(set_epoch=lambda epoch: None)
    solver.optimizer = object()
    solver.device = "cpu"
    solver.ema = None
    solver.scaler = object()
    solver.lr_warmup_scheduler = None
    solver.writer = None
    solver.afss = None


def test_checkpoint_paths_include_last_after_stop_epoch(tmp_path):
    solver = _build_solver(tmp_path)

    checkpoint_paths = solver._build_checkpoint_paths(epoch=6, checkpoint_freq=4)

    assert tmp_path / "last.pth" in checkpoint_paths


def test_load_best_stg1_missing_is_safe(tmp_path):
    solver = _build_solver(tmp_path)

    loaded = solver._load_best_stg1_if_available()

    assert loaded is False


def test_amp_epoch_failure_loads_last_and_retrains_fp32(monkeypatch, tmp_path):
    solver = _build_solver(tmp_path)
    _attach_train_rollback_state(solver)
    (tmp_path / "last.pth").write_bytes(b"checkpoint")
    args = SimpleNamespace(
        clip_max_norm=0,
        print_freq=1,
        plot_train_batch_freq=1000,
        epoches=3,
        verbose_type="origin",
        use_amp_fallback_fp32=True,
    )
    train_calls = []

    def _fake_train_one_epoch(*args_, **kwargs):
        train_calls.append(kwargs)
        if len(train_calls) == 1:
            return {
                "_amp_epoch_failed": True,
                "_failed_step": 7,
                "_failed_reason": "pred_boxes contains NaN/Inf",
            }
        return {"loss": 1.0}

    loaded = []
    monkeypatch.setattr("engine.solver.det_solver.train_one_epoch", _fake_train_one_epoch)
    monkeypatch.setattr(solver, "load_resume_state", lambda path: loaded.append(path))
    monkeypatch.setattr(solver, "_apply_epoch_stage_transition", lambda epoch: None)

    train_stats = solver._train_one_epoch_with_amp_rollback(epoch=2, args=args)

    assert train_stats == {"loss": 1.0}
    assert loaded == [str(tmp_path / "last.pth")]
    assert len(train_calls) == 2
    assert train_calls[0]["use_amp_fallback_fp32"] is True
    assert train_calls[0]["force_fp32"] is False
    assert train_calls[1]["use_amp_fallback_fp32"] is False
    assert train_calls[1]["force_fp32"] is True


def test_amp_epoch_failure_counter_disables_amp_after_three_failures(monkeypatch, tmp_path):
    solver = _build_solver(tmp_path)
    _attach_train_rollback_state(solver)
    (tmp_path / "last.pth").write_bytes(b"checkpoint")
    args = SimpleNamespace(
        clip_max_norm=0,
        print_freq=1,
        plot_train_batch_freq=1000,
        epoches=6,
        verbose_type="origin",
        use_amp_fallback_fp32=True,
    )
    train_calls = []

    def _fake_train_one_epoch(*args_, **kwargs):
        train_calls.append(kwargs)
        if kwargs.get("force_fp32", False):
            return {"loss": 1.0}
        return {
            "_amp_epoch_failed": True,
            "_failed_step": 0,
            "_failed_reason": "pred_boxes contains NaN/Inf",
        }

    monkeypatch.setattr("engine.solver.det_solver.train_one_epoch", _fake_train_one_epoch)
    monkeypatch.setattr(solver, "load_resume_state", lambda path: None)
    monkeypatch.setattr(solver, "_apply_epoch_stage_transition", lambda epoch: None)

    for epoch in range(3):
        solver._train_one_epoch_with_amp_rollback(epoch=epoch, args=args)

    solver._train_one_epoch_with_amp_rollback(epoch=3, args=args)

    assert solver.amp_fallback_failures == 3
    assert train_calls[0]["use_amp_fallback_fp32"] is True
    assert train_calls[2]["use_amp_fallback_fp32"] is True
    assert train_calls[4]["use_amp_fallback_fp32"] is True
    assert train_calls[6]["force_fp32"] is True
    assert train_calls[6]["use_amp_fallback_fp32"] is False


def test_save_eval_if_available_skips_obb_evaluator_without_eval(monkeypatch, tmp_path):
    solver = _build_solver(tmp_path)
    calls = []
    monkeypatch.setattr(
        "engine.solver.det_solver.dist_utils.save_on_master",
        lambda obj, path: calls.append((obj, path)),
    )
    obb_evaluator = SimpleNamespace(coco_eval={"bbox": SimpleNamespace(cocoGt=object())})

    saved = solver._save_eval_if_available(obb_evaluator)

    assert saved is False
    assert calls == []


def test_save_eval_if_available_saves_standard_coco_eval(monkeypatch, tmp_path):
    solver = _build_solver(tmp_path)
    calls = []
    eval_payload = {"precision": [1.0]}
    monkeypatch.setattr(
        "engine.solver.det_solver.dist_utils.save_on_master",
        lambda obj, path: calls.append((obj, path)),
    )
    coco_evaluator = SimpleNamespace(coco_eval={"bbox": SimpleNamespace(eval=eval_payload)})

    saved = solver._save_eval_if_available(coco_evaluator)

    assert saved is True
    assert calls == [(eval_payload, tmp_path / "eval.pth")]


def test_best_stat_roundtrip_in_state_dict(monkeypatch, tmp_path):
    solver = _build_solver(tmp_path)
    solver.best_stat = {
        "epoch": 8,
        "avg_metric": 0.66,
        "coco_eval_bbox": 0.66,
    }

    monkeypatch.setattr("engine.solver.det_solver.BaseSolver.state_dict", lambda self: {"dummy": 1})
    monkeypatch.setattr("engine.solver.det_solver.BaseSolver.load_state_dict", lambda self, state: None)

    state = solver.state_dict()

    assert "best_stat" in state
    assert state["best_stat"]["avg_metric"] == 0.66

    solver2 = _build_solver(tmp_path)
    solver2.load_state_dict(state)

    assert solver2.best_stat["epoch"] == 8
    assert solver2.best_stat["avg_metric"] == 0.66


def test_bootstrap_best_stat_from_eval_only_when_missing(tmp_path):
    solver = _build_solver(tmp_path)
    solver.best_stat = {"epoch": 3, "avg_metric": 0.9, "coco_eval_bbox": 0.9}

    solver._bootstrap_best_stat_from_eval(
        test_stats={"coco_eval_bbox": [0.1]},
        epoch=10,
    )

    assert solver.best_stat["epoch"] == 3
    assert solver.best_stat["avg_metric"] == 0.9


def test_baseline_log_monitor_stop_decision_from_solver_config(tmp_path):
    baseline_path = tmp_path / "baseline_log.txt"
    baseline_path.write_text(
        json.dumps({"epoch": 2, "test_coco_eval_bbox": [0.50]}) + "\n"
        + json.dumps({"epoch": 3, "test_coco_eval_bbox": [0.52]}) + "\n"
    )
    solver = _build_solver(tmp_path)
    solver.cfg.yaml_cfg = {
        "baseline_log_monitor": {
            "enabled": True,
            "path": str(baseline_path),
            "start_ratio": 0.5,
            "min_ap_gap": 0.03,
            "patience": 2,
        }
    }

    solver._build_baseline_log_monitor(total_epochs=4)
    first = solver._check_baseline_log_monitor({"test_coco_eval_bbox": [0.46]}, epoch=2)
    second = solver._check_baseline_log_monitor({"test_coco_eval_bbox": [0.48]}, epoch=3)

    assert first.should_stop is False
    assert second.should_stop is True


def test_baseline_log_monitor_colors_diff_by_gap(monkeypatch, tmp_path):
    baseline_path = tmp_path / "baseline_log.txt"
    baseline_path.write_text(json.dumps({"epoch": 2, "test_coco_eval_bbox": [0.50]}) + "\n")
    solver = _build_solver(tmp_path)
    solver.cfg.yaml_cfg = {
        "baseline_log_monitor": {
            "enabled": True,
            "path": str(baseline_path),
            "start_ratio": 0.5,
            "min_ap_gap": 0.03,
            "patience": 2,
        }
    }
    messages = []
    monkeypatch.setattr("engine.solver.det_solver.logger.info", messages.append)

    solver._build_baseline_log_monitor(total_epochs=4)
    solver._check_baseline_log_monitor({"test_coco_eval_bbox": [0.46]}, epoch=2)

    diff_messages = [message for message in messages if "diff=" in message]
    assert diff_messages
    assert "\033[91m" in diff_messages[-1]
    assert "diff=-0.0400" in diff_messages[-1]
    assert diff_messages[-1].endswith("\033[0m")


def test_baseline_log_monitor_colors_ahead_and_small_gap(monkeypatch, tmp_path):
    baseline_path = tmp_path / "baseline_log.txt"
    baseline_path.write_text(
        json.dumps({"epoch": 2, "test_coco_eval_bbox": [0.50]}) + "\n"
        + json.dumps({"epoch": 3, "test_coco_eval_bbox": [0.50]}) + "\n"
    )
    solver = _build_solver(tmp_path)
    solver.cfg.yaml_cfg = {
        "baseline_log_monitor": {
            "enabled": True,
            "path": str(baseline_path),
            "start_ratio": 0.5,
            "min_ap_gap": 0.03,
            "patience": 2,
        }
    }
    messages = []
    monkeypatch.setattr("engine.solver.det_solver.logger.info", messages.append)

    solver._build_baseline_log_monitor(total_epochs=4)
    solver._check_baseline_log_monitor({"test_coco_eval_bbox": [0.51]}, epoch=2)
    solver._check_baseline_log_monitor({"test_coco_eval_bbox": [0.48]}, epoch=3)

    diff_messages = [message for message in messages if "diff=" in message]
    assert "\033[92m" in diff_messages[-2]
    assert "diff=0.0100" in diff_messages[-2]
    assert "\033[93m" in diff_messages[-1]
    assert "diff=-0.0200" in diff_messages[-1]
