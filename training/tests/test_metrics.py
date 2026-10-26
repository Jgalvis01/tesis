"""
Pruebas para B10 (`test_metrics.py`):
- Predicciones perfectas producen métricas = 1.0 (accuracy, balanced_acc, macro_f1, mel_recall, macro_auc, mel_auc, especificidad).
- Predicciones aleatorias caen en el rango esperado.
- `evaluate_model` usa `argmax` puro por defecto, guarda `*_probs.npy` y `*_labels.npy`,
  incluye AUC macro y AUC MEL, especificidad por clase, IC 95% por bootstrap (1000) y
  registra `checkpoint_path`, `mel_threshold`, `tta` y `prior_alpha` en `summary.json`.
"""

import json
import numpy as np
import tensorflow as tf

from src.evaluation.metrics import (
    compute_metrics_from_arrays,
    evaluate_model,
)
from src.data.dataset_loader import CLASS_ORDER


LABEL_MAP = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}


def test_perfect_predictions_give_one():
    n_per_class = 20
    y_true = np.repeat(np.arange(7), n_per_class)
    # Probabilidades casi one-hot (0.994 en clase verdadera, 0.001 en las demás)
    probs = np.full((len(y_true), 7), 0.001, dtype=np.float64)
    probs[np.arange(len(y_true)), y_true] = 0.994

    summary, _, cm, _ = compute_metrics_from_arrays(
        y_true=y_true,
        probabilities=probs,
        label_map=LABEL_MAP,
        mel_class_index=4,
        bootstrap_samples=200,
        seed=42,
    )

    assert np.isclose(summary["accuracy"], 1.0)
    assert np.isclose(summary["balanced_accuracy"], 1.0)
    assert np.isclose(summary["macro_f1"], 1.0)
    assert np.isclose(summary["recall_melanoma"], 1.0)
    assert np.isclose(summary["macro_auc_ovr"], 1.0)
    assert np.isclose(summary["mel_auc"], 1.0)
    for cls in CLASS_ORDER:
        assert np.isclose(summary["per_class"][cls]["specificity"], 1.0)
        assert np.isclose(summary["per_class"][cls]["f1_score"], 1.0)


def test_random_predictions_in_expected_range_and_evaluate_model_artifacts(tmp_path):
    rng = np.random.default_rng(42)
    n_samples = 140
    y_true = np.repeat(np.arange(7), n_samples // 7)
    logits = rng.normal(size=(n_samples, 7)).astype(np.float32)
    probs = tf.nn.softmax(logits, axis=-1).numpy()

    summary, _, _, _ = compute_metrics_from_arrays(
        y_true=y_true,
        probabilities=probs,
        label_map=LABEL_MAP,
        mel_class_index=4,
        bootstrap_samples=1000,
        seed=42,
    )
    assert 0.02 <= summary["accuracy"] <= 0.35
    assert 0.02 <= summary["macro_f1"] <= 0.35
    assert 0.30 <= summary["macro_auc_ovr"] <= 0.70
    assert "bootstrap_ci_95" in summary
    for k in ("accuracy", "macro_f1", "balanced_accuracy", "mel_sensitivity"):
        lo, hi = summary["bootstrap_ci_95"][k]
        assert 0.0 <= lo <= hi <= 1.0

    # Verificar evaluate_model con modelo pequeño sobre tf.data.Dataset
    x = rng.normal(size=(28, 8)).astype(np.float32)
    y = np.repeat(np.arange(7), 4).astype(np.int32)
    ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(7)

    inp = tf.keras.Input(shape=(8,))
    out = tf.keras.layers.Dense(7, activation="softmax")(inp)
    model = tf.keras.Model(inp, out)

    eval_out = evaluate_model(
        model=model,
        test_ds=ds,
        val_ds=ds,
        label_map=LABEL_MAP,
        output_dir=tmp_path,
        mel_class_index=4,
        loaded_model_path="/tmp/fake_best_model.keras",
        bootstrap_samples=100,
    )

    assert (tmp_path / "test_probs.npy").exists()
    assert (tmp_path / "test_labels.npy").exists()
    assert (tmp_path / "val_probs.npy").exists()
    assert (tmp_path / "val_labels.npy").exists()
    assert (tmp_path / "summary.json").exists()

    persisted = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert persisted["checkpoint_path"] == "/tmp/fake_best_model.keras"
    assert persisted["mel_threshold"] is None  # argmax puro por defecto
    assert persisted["tta"] is False
    assert persisted["prior_alpha"] == 0.0
    assert eval_out["accuracy"] == persisted["accuracy"]

