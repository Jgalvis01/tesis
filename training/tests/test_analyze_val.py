"""
Pruebas unitarias en CPU para las funciones puras de `scripts/analyze_val.py` (Fase D2, Adenda v3.0):
- `compute_ensemble_probs`
- `bootstrap_metric_ci`
- `evaluate_predictions_full`
- `compute_mel_frontier_curve`
- `top_confused_pairs`
- `compute_end_of_training_trend`
- `generate_tta_views_np`
"""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from scripts.analyze_val import (
    compute_ensemble_probs,
    bootstrap_metric_ci,
    evaluate_predictions_full,
    compute_mel_frontier_curve,
    top_confused_pairs,
    compute_end_of_training_trend,
    generate_tta_views_np,
)


def _make_synthetic_probs(n: int = 280, k: int = 7, seed: int = 42, noise: float = 0.25):
    rng = np.random.default_rng(seed)
    y_true = np.repeat(np.arange(k), n // k)
    if len(y_true) < n:
        y_true = np.concatenate([y_true, np.arange(n - len(y_true))])
    logits = rng.normal(0.0, noise, size=(n, k))
    for i, c in enumerate(y_true):
        logits[i, c] += 1.8
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    probs = exp_l / np.sum(exp_l, axis=1, keepdims=True)
    return y_true, probs


def test_compute_ensemble_probs_uniform_and_weighted():
    _, p1 = _make_synthetic_probs(n=70, k=7, seed=1)
    _, p2 = _make_synthetic_probs(n=70, k=7, seed=2)
    _, p3 = _make_synthetic_probs(n=70, k=7, seed=3)

    ens = compute_ensemble_probs([p1, p2, p3])
    assert ens.shape == (70, 7)
    np.testing.assert_allclose(np.sum(ens, axis=1), np.ones(70), atol=1e-7)
    np.testing.assert_allclose(ens, (p1 + p2 + p3) / 3.0, atol=1e-7)

    ens_w = compute_ensemble_probs([p1, p2], weights=[0.75, 0.25])
    np.testing.assert_allclose(ens_w, 0.75 * p1 + 0.25 * p2, atol=1e-7)

    with pytest.raises(ValueError):
        compute_ensemble_probs([])
    with pytest.raises(ValueError):
        compute_ensemble_probs([p1, p2[:10]])


def test_bootstrap_metric_ci_reproducibility_and_bounds():
    y_true, probs = _make_synthetic_probs(n=210, k=7, seed=10, noise=0.9)
    y_pred = np.argmax(probs, axis=1)
    f1_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)

    point1, low1, high1 = bootstrap_metric_ci(y_true, y_pred, f1_fn, n_boot=500, seed=42)
    point2, low2, high2 = bootstrap_metric_ci(y_true, y_pred, f1_fn, n_boot=500, seed=42)

    assert point1 == pytest.approx(point2)
    assert low1 == pytest.approx(low2)
    assert high1 == pytest.approx(high2)
    assert 0.0 <= low1 <= point1 <= high1 <= 1.0
    assert high1 > low1


def test_evaluate_predictions_full_gate_breakdown():
    y_true, probs = _make_synthetic_probs(n=210, k=7, seed=7, noise=0.3)
    res = evaluate_predictions_full(y_true, probs, mel_idx=4, n_boot=100, seed=42)

    assert res["accuracy"] >= 0.85
    assert res["macro_f1"] >= 0.85
    assert res["gate"]["passed"] is True
    assert res["gate"]["failed_criteria"] == []

    # Forzar fallo únicamente en recall de MEL (clase 4)
    probs_low_mel = probs.copy()
    mel_rows = np.where(y_true == 4)[0]
    probs_low_mel[mel_rows, 4] = 0.01
    probs_low_mel[mel_rows, 5] = 0.90
    probs_low_mel /= np.sum(probs_low_mel, axis=1, keepdims=True)

    res_fail_mel = evaluate_predictions_full(y_true, probs_low_mel, mel_idx=4, n_boot=50, seed=42)
    assert res_fail_mel["gate"]["acc_ok"] is True
    assert res_fail_mel["gate"]["mel_ok"] is False
    assert res_fail_mel["gate"]["passed"] is False
    assert len(res_fail_mel["gate"]["failed_criteria"]) == 1
    assert res_fail_mel["gate"]["failed_criteria"][0].startswith("mel(")


def test_compute_mel_frontier_curve_monotonic_and_target_points():
    y_true, probs = _make_synthetic_probs(n=350, k=7, seed=99, noise=0.85)
    frontier = compute_mel_frontier_curve(
        y_true, probs, mel_idx=4, target_recalls=(0.65, 0.70, 0.80, 0.90)
    )
    curve = frontier["curve"]
    assert len(curve) == 56  # 0.05 .. 0.60 inclusive, paso 0.01
    assert curve[0]["threshold"] == pytest.approx(0.05)
    assert curve[-1]["threshold"] == pytest.approx(0.60)

    recalls = [r["mel_recall"] for r in curve]
    specs = [r["mel_specificity"] for r in curve]
    # Al subir el umbral t, el recall de MEL es no creciente y la especificidad es no decreciente
    assert all(recalls[i] >= recalls[i + 1] - 1e-9 for i in range(len(recalls) - 1))
    assert all(specs[i] <= specs[i + 1] + 1e-9 for i in range(len(specs) - 1))

    for key, target_val in [("0.65", 0.65), ("0.70", 0.70), ("0.80", 0.80), ("0.90", 0.90)]:
        pt = frontier["target_points"][key]
        assert pt["mel_recall"] >= target_val


def test_top_confused_pairs_and_trend_and_tta_views():
    y_true = np.array([4, 4, 4, 2, 2, 5, 5, 5, 0])
    y_pred = np.array([5, 5, 4, 5, 2, 5, 5, 4, 0])
    pairs = top_confused_pairs(y_true, y_pred, top_k=3)
    assert pairs[0]["true_class"] == "mel"
    assert pairs[0]["pred_class"] == "nv"
    assert pairs[0]["count"] == 2

    # Tendencia creciente vs meseta
    inc_series = np.linspace(0.50, 0.72, 40)
    tr_inc = compute_end_of_training_trend(inc_series, window=5, last_k=10)
    assert tr_inc["slope_per_epoch_last10"] > 0.001
    assert tr_inc["status"] == "Seguía mejorando"
    assert tr_inc["best_raw_epoch"] == 40

    flat_series = np.concatenate([np.linspace(0.50, 0.70, 25), np.full(15, 0.70)])
    tr_flat = compute_end_of_training_trend(flat_series, window=5, last_k=10)
    assert abs(tr_flat["slope_per_epoch_last10"]) < 1e-6
    assert tr_flat["status"] == "En meseta (convergido)"

    # Vistas TTA (4 y 8 simetrías D4 distintas)
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(2, 8, 8, 3), dtype=np.uint8)
    v4 = generate_tta_views_np(img, n_views=4)
    v8 = generate_tta_views_np(img, n_views=8)
    assert len(v4) == 4
    assert len(v8) == 8
    # Las 8 vistas deben ser mutuamente distintas para un parche asimétrico
    for i in range(8):
        for j in range(i + 1, 8):
            assert not np.array_equal(v8[i], v8[j])

