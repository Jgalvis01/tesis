"""
Cálculo de pesos por clase para compensar desbalance.

Weights are computed from the original training rows, before any
augmentation. They are passed as per-example sample weights.
"""

import numpy as np
def compute_weights(y_train: np.ndarray, mode: str = "balanced_original",
                    n_classes: int | None = None) -> dict:
    """
    Calcula pesos por clase inversamente proporcionales a su frecuencia.

    Args:
        y_train: Array de etiquetas numéricas del set de entrenamiento.

    Returns:
        Diccionario {class_index: weight}.
    """
    if mode == "none":
        return {}
    if n_classes is None:
        n_classes = int(np.max(y_train)) + 1
    counts = np.bincount(y_train.astype(int), minlength=n_classes).astype(float)
    if np.any(counts == 0):
        raise ValueError("Cannot calculate class weights for a class absent from train.")
    classes = np.arange(n_classes)
    balanced = len(y_train) / (n_classes * counts)
    if mode == "sqrt_balanced":
        balanced = np.sqrt(balanced)
    elif mode != "balanced_original":
        raise ValueError(f"Unknown class weight mode: {mode}")
    return dict(zip(classes.astype(int), balanced))


def weights_vector(y_train: np.ndarray, n_classes: int, mode: str = "balanced_original") -> np.ndarray:
    weights = compute_weights(y_train, mode, n_classes=n_classes)
    return np.asarray([weights.get(index, 1.0) for index in range(n_classes)], dtype=np.float32)
