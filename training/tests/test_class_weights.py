"""
Pruebas para B4: modos `balanced_original`, `sqrt_balanced` y `none`, y verificación
sobre el split agrupado real con tolerancia ±5%.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from src.data.class_weights import compute_weights, weights_vector
from src.data.dataset_loader import CLASS_ORDER


def test_balanced_and_none_modes():
    y = np.array([0, 0, 0, 1, 1, 2])
    w_bal = compute_weights(y, "balanced_original")
    w_sqrt = compute_weights(y, "sqrt_balanced")
    w_none = compute_weights(y, "none")

    assert w_none == {}
    assert w_bal[0] < w_bal[1] < w_bal[2]
    assert w_sqrt[2] < w_bal[2]
    np.testing.assert_allclose(
        weights_vector(y, 3, "none"),
        np.ones(3, dtype=np.float32),
    )


def test_sqrt_balanced_on_real_split_within_5_percent():
    split_csv = Path(__file__).resolve().parents[1] / "splits" / "ham10000_grouped_seed42.csv"
    df = pd.read_csv(split_csv)
    train_df = df[df["split"] == "train"]
    label_map = {lbl: idx for idx, lbl in enumerate(CLASS_ORDER)}
    y_train = train_df["dx"].map(label_map).values

    vec = weights_vector(y_train, len(CLASS_ORDER), mode="sqrt_balanced")
    computed = {cls: float(vec[label_map[cls]]) for cls in CLASS_ORDER}

    expected = {
        "nv": 0.46,
        "mel": 1.13,
        "bkl": 1.14,
        "bcc": 1.67,
        "akiec": 2.09,
        "vasc": 3.17,
        "df": 3.53,
    }
    for cls, exp_val in expected.items():
        rel_err = abs(computed[cls] - exp_val) / exp_val
        assert rel_err <= 0.05, f"{cls}: obtenido {computed[cls]:.4f}, esperado {exp_val} (±5%)"
