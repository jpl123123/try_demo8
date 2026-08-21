"""SqueezeAttention calibration: layer importance -> KMeans(3) -> per-layer
window budgets (port of SqueezeAttention-main utils_hh/modify_llama_drop.py).

Semantics (verified against the upstream source):
- per-layer importance = mean token cosine similarity between the attention
  sublayer input and the post-attention residual stream;
- ``KMeans(n_clusters=3)`` on the L x 1 vector; classes sorted by center;
  class3 (HIGHEST cos-sim = least changed = least important) gets the small
  ``kv_class3`` budget; class1+class2 share the reallocated remainder;
- budget conservation: ``sum(windows) == num_layers * ini_size * prompt_len``
  (up to int rounding);
- degenerate inputs (single value / NaN / fewer layers than clusters) degrade
  to uniform windows — never raise (workbench calibration contract).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


def layer_mean_scores(scores: Sequence[Sequence[float] | None]) -> list[float]:
    """Per-layer mean of token cos-sim values (NaN -> 0.0, empty -> 0.0)."""
    out: list[float] = []
    for layer_scores in scores or []:
        vals: list[float] = []
        for value in layer_scores or []:
            try:
                v = float(value)
            except (TypeError, ValueError):
                continue
            if v != v:  # NaN
                v = 0.0
            vals.append(v)
        out.append(float(sum(vals)) / len(vals) if vals else 0.0)
    return out


def cluster_layers(scores: Sequence[float], n_clusters: int = 3):
    """Tiny 1D k-means (k-means++ init, deterministic seed).  Returns
    ``(labels, centers)``; degenerate input yields a single center."""
    X = np.asarray([float(s) for s in scores], dtype=float).reshape(-1, 1)
    n = int(X.shape[0])
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 1), dtype=float)
    unique = np.unique(X, axis=0)
    k = min(max(1, int(n_clusters)), int(unique.shape[0]))
    if k <= 1:
        return np.zeros(n, dtype=np.int64), X[:1].copy()

    rng = np.random.RandomState(0)
    centers = np.zeros((k, 1), dtype=float)
    centers[0] = X[rng.randint(n)]
    for c in range(1, k):
        dist = ((X[:, None, :] - centers[None, :c, :]) ** 2).min(axis=1)
        probs = dist[:, 0]
        total = float(probs.sum())
        if total <= 0:
            centers[c] = X[rng.randint(n)]
            continue
        centers[c] = X[rng.choice(n, p=probs / total)]
    labels = np.zeros(n, dtype=np.int64)
    for _ in range(100):
        dist = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        new_labels = dist.argmin(axis=1).astype(np.int64)
        new_centers = centers.copy()
        for c in range(k):
            mask = new_labels == c
            if bool(mask.any()):
                new_centers[c] = X[mask].mean(axis=0)
        if np.array_equal(new_labels, labels):
            labels, centers = new_labels, new_centers
            break
        labels, centers = new_labels, new_centers
    return labels, centers


def global_window(windows: Sequence[int]) -> int:
    if not windows:
        return 0
    return int(round(float(sum(int(w) for w in windows)) / len(windows)))


def compute_layer_windows(
    layer_means: Sequence[float],
    raw_scores: Sequence[Any],
    num_layers: int,
    ini_size: float,
    kv_class3: float,
    prompt_len: int,
) -> list[int]:
    """Budget math (upstream modify_llama_drop.py:518-542)."""
    num_layers = int(num_layers)
    prompt_len = int(prompt_len)
    if num_layers <= 0:
        return []
    if prompt_len <= 0:
        return [0] * num_layers
    means = [float(m) for m in layer_means]
    if len(means) < num_layers:
        means.extend([0.0] * (num_layers - len(means)))
    means = means[:num_layers]

    labels, centers = cluster_layers(means, n_clusters=3)
    if len(centers) <= 1:
        base = round(float(ini_size) * prompt_len)
        return [base] * num_layers

    sorted_centers = np.argsort(centers.flatten())
    class3 = int(sorted_centers[-1])
    n3 = int((labels == class3).sum())
    n_a = num_layers - n3
    if n_a <= 0:
        base = round(float(ini_size) * prompt_len)
        return [base] * num_layers
    a = (num_layers * float(ini_size) - n3 * float(kv_class3)) / n_a
    windows: list[int] = []
    for i in range(num_layers):
        if int(labels[i]) == class3:
            windows.append(int(float(kv_class3) * prompt_len))
        else:
            windows.append(int(a * prompt_len))
    return windows


def calibrate_windows(
    scores: Sequence[Sequence[float] | None],
    num_layers: int,
    ini_size: float,
    kv_class3: float,
    prompt_len: int,
    n_clusters: int = 3,
) -> dict[str, Any]:
    """Full calibration: ``{"windows": [...], "global_window": int}``.

    ``scores`` = per-layer per-token cos-sim lists (may be empty / ragged).
    """
    num_layers = int(num_layers)
    if num_layers <= 0:
        return {"windows": [], "global_window": 0}
    means = layer_mean_scores(scores)
    windows = compute_layer_windows(means, scores, num_layers, ini_size, kv_class3, prompt_len)
    return {"windows": windows, "global_window": global_window(windows)}
