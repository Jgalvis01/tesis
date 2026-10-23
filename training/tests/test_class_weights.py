import numpy as np

from src.data.class_weights import compute_weights


def test_balanced_weights_use_original_distribution():
    weights = compute_weights(np.array([0, 0, 0, 1, 1, 2]), "balanced_original")
    assert weights[0] < weights[1] < weights[2]


def test_sqrt_weights_are_less_extreme():
    balanced = compute_weights(np.array([0, 0, 0, 1, 1, 2]), "balanced_original")
    square_root = compute_weights(np.array([0, 0, 0, 1, 1, 2]), "sqrt_balanced")
    assert square_root[2] < balanced[2]
