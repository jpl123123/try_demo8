"""L0: calibration contract + drop math."""

from __future__ import annotations

from squeezeattention_ascend.core.calibration import (
    calibrate_windows,
    cluster_layers,
    compute_layer_windows,
    global_window,
    layer_mean_scores,
)
from squeezeattention_ascend.core.drop import drop_block_ids, should_drop


def test_empty():
    result = calibrate_windows([], 0, 0.21, 0.08, 2048)
    assert result["windows"] == []
    assert result["global_window"] == 0


def test_uniform_single_value():
    result = calibrate_windows([[0.5] * 100] * 12, 12, 0.21, 0.08, 2048, n_clusters=3)
    assert len(set(result["windows"])) == 1
    assert result["windows"][0] == round(0.21 * 2048)


def test_fewer_layers_than_clusters():
    result = calibrate_windows([[0.1] * 50, [0.9] * 50], 2, 0.21, 0.08, 1024, n_clusters=3)
    assert len(result["windows"]) == 2
    assert abs(sum(result["windows"]) / 2 - 0.21 * 1024) <= 2


def test_negative_similarities():
    result = calibrate_windows([[-0.9] * 100] * 6 + [[0.9] * 100] * 6, 12, 0.21, 0.08, 2048)
    assert all(0 < w <= 2048 for w in result["windows"])


def test_nan_scores():
    result = calibrate_windows([[float("nan")] * 10] * 4, 4, 0.21, 0.08, 100)
    assert len(result["windows"]) == 4


def test_budget_conserved():
    scores = [[0.1] * 100] * 6 + [[0.5] * 100] * 6 + [[0.9] * 100] * 6
    result = calibrate_windows(scores, 18, 0.21, 0.08, 2048, n_clusters=3)
    total = sum(result["windows"])
    target = 18 * round(0.21 * 2048)
    assert abs(total - target) <= 18


def test_layer_mean_scores():
    assert layer_mean_scores([[], [1.0, 2.0], []]) == [0.0, 1.5, 0.0]


def test_cluster_degenerate():
    labels, centers = cluster_layers([0.5] * 8, n_clusters=3)
    assert len(labels) == 8
    assert len(centers) == 1


def test_global_window():
    assert global_window([1, 2, 3]) == 2
    assert global_window([]) == 0


def test_zero_prompt():
    assert compute_layer_windows([0] * 4, [1.0], 4, 0.21, 0.08, 0) == [0] * 4


def test_uniform_fallback_no_hook():
    result = calibrate_windows([[] for _ in range(12)], 12, 0.21, 0.08, 2048)
    assert result["windows"] == [round(0.21 * 2048)] * 12


def test_drop_block_ids():
    kept = drop_block_ids(list(range(64)), 16, 430, 4)
    assert kept
    assert kept[-1] == 63  # tail always survives
    assert 0 in kept  # sink block (4 sink tokens fit in block 0)
    assert len(kept) < 64
    assert should_drop(431, 430) is True
    assert should_drop(430, 430) is False
