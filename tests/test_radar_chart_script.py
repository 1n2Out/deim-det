import importlib

import pytest


def import_radar_module(monkeypatch):
    monkeypatch.setenv("MPLBACKEND", "Agg")
    return importlib.import_module("tools.visualization.radarmap")


def test_load_data_returns_copy_of_builtin_data(monkeypatch):
    radar = import_radar_module(monkeypatch)

    data = radar.load_data()
    data["names"].append("changed")

    assert data != radar.DEFAULT_DATA
    assert radar.load_data() == radar.DEFAULT_DATA


def test_validate_chart_data_accepts_variable_metric_and_model_counts(monkeypatch):
    radar = import_radar_module(monkeypatch)
    data = {
        "names": ["AP", "AP50", "AP75", "Recall"],
        "small": [0.1, 0.2, 0.3, 0.4],
        "medium": [0.2, 0.3, 0.4, 0.5],
        "large": [0.3, 0.4, 0.5, 0.6],
    }

    names, models = radar.validate_chart_data(data)

    assert names == data["names"]
    assert list(models) == ["small", "medium", "large"]


def test_validate_chart_data_rejects_metric_length_mismatch(monkeypatch):
    radar = import_radar_module(monkeypatch)
    data = {
        "names": ["AP", "AP50", "AP75"],
        "broken": [0.1, 0.2],
    }

    with pytest.raises(ValueError, match="broken"):
        radar.validate_chart_data(data)


def test_build_metric_ranges_rounds_each_metric_to_tenth_steps(monkeypatch):
    radar = import_radar_module(monkeypatch)
    models = {
        "model-a": [0.34, 0.86],
        "model-b": [0.45, 0.91],
    }

    ranges = radar.build_metric_ranges(models, step=0.1)

    assert ranges == [
        {"min": 0.3, "max": 0.5, "ticks": [0.3, 0.4, 0.5]},
        {"min": 0.8, "max": 1.0, "ticks": [0.8, 0.9, 1.0]},
    ]


def test_normalize_models_uses_independent_metric_ranges(monkeypatch):
    radar = import_radar_module(monkeypatch)
    models = {
        "model-a": [0.34, 0.86],
        "model-b": [0.45, 0.91],
    }
    ranges = [
        {"min": 0.3, "max": 0.5, "ticks": [0.3, 0.4, 0.5]},
        {"min": 0.8, "max": 1.0, "ticks": [0.8, 0.9, 1.0]},
    ]

    normalized = radar.normalize_models(models, ranges)

    assert normalized["model-a"] == pytest.approx([0.2, 0.3])
    assert normalized["model-b"] == pytest.approx([0.75, 0.55])


def test_find_best_metric_points_selects_highest_value_per_metric(monkeypatch):
    radar = import_radar_module(monkeypatch)
    models = {
        "model-a": [0.34, 0.91, 0.70],
        "model-b": [0.45, 0.86, 0.75],
        "model-c": [0.41, 0.90, 0.72],
    }

    best_points = radar.find_best_metric_points(models)

    assert best_points == [
        {"model": "model-b", "value": 0.45, "metric_index": 0},
        {"model": "model-a", "value": 0.91, "metric_index": 1},
        {"model": "model-b", "value": 0.75, "metric_index": 2},
    ]


def test_metric_tick_labels_skip_center_tick(monkeypatch):
    radar = import_radar_module(monkeypatch)

    class FakeAxis:
        def __init__(self):
            self.labels = []

        def text(self, angle, radius, label, **kwargs):
            self.labels.append((angle, radius, label))

    ax = FakeAxis()
    radar.add_metric_tick_labels(
        ax,
        [0.0, 1.0, 0.0],
        [
            {"min": 0.3, "max": 0.5, "ticks": [0.3, 0.4, 0.5]},
            {"min": 0.8, "max": 1.0, "ticks": [0.8, 0.9, 1.0]},
        ],
    )

    assert [label for _, _, label in ax.labels] == ["0.4", "0.5", "0.9", "1.0"]
    assert all(radius > 0 for _, radius, _ in ax.labels)


def test_style_tables_have_fifteen_unique_colors_and_markers(monkeypatch):
    radar = import_radar_module(monkeypatch)

    assert len(radar.COLORS) >= 15
    assert len(radar.MARKERS) >= 15
    assert len(set(radar.COLORS[:15])) == 15
    assert len(set(radar.MARKERS[:15])) == 15


def test_best_label_radius_is_outside_data_region(monkeypatch):
    radar = import_radar_module(monkeypatch)

    assert radar.get_best_label_radius(independent_metric_scale=True, ylim=(0.0, 1.0)) == 1.12
    assert radar.get_best_label_radius(independent_metric_scale=False, ylim=(0.3, 0.9)) == pytest.approx(0.972)


def test_best_value_label_offset_stays_next_to_point(monkeypatch):
    radar = import_radar_module(monkeypatch)

    assert radar.get_best_value_label_offset(0.0) == (9, 0)
    assert radar.get_best_value_label_offset(3.14159) == (-9, 0)


def test_legend_layout_moves_below_chart_for_many_models(monkeypatch):
    radar = import_radar_module(monkeypatch)

    assert radar.get_legend_layout(7)["loc"] == "upper right"
    many_model_layout = radar.get_legend_layout(13)

    assert many_model_layout["loc"] == "upper center"
    assert many_model_layout["bbox_to_anchor"] == (0.5, -0.08)
    assert many_model_layout["ncol"] == 5
