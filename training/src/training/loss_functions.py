"""
Funciones de pérdida para el entrenamiento.

Soporta:
- `sparse_categorical_crossentropy` (por defecto, etiquetas enteras).
- `categorical_crossentropy` con `label_smoothing` sobre etiquetas one-hot
  (Keras 3 no admite `label_smoothing` en `SparseCategoricalCrossentropy`).
Focal Loss fue retirada y archivada en `archive/focal_loss.py` tras el diagnóstico E1_B.
"""

import tensorflow as tf


def is_one_hot_loss(config: dict | None = None) -> bool:
    """Indica si la configuración requiere etiquetas one-hot (CategoricalCrossentropy / label_smoothing)."""
    if not config:
        return False
    loss_type = str(config.get("loss_type", config.get("loss", "sparse_categorical_crossentropy"))).lower()
    training = config.get("training", {})
    if isinstance(training, dict):
        loss_type = str(training.get("loss", loss_type)).lower()
    label_smoothing = float(
        config.get(
            "label_smoothing",
            training.get("label_smoothing", 0.0) if isinstance(training, dict) else 0.0,
        )
    )
    return bool(
        loss_type in ("categorical_crossentropy", "cce")
        or label_smoothing > 0.0
        or config.get("one_hot_labels", False)
    )


def get_loss(config: dict | None = None) -> tf.keras.losses.Loss:
    """
    Retorna la función de pérdida configurada (`SparseCategoricalCrossentropy` o
    `CategoricalCrossentropy(label_smoothing=...)`).
    """
    loss_type = "sparse_categorical_crossentropy"
    label_smoothing = 0.0
    if config:
        loss_type = str(config.get("loss_type", config.get("loss", loss_type))).lower()
        training = config.get("training", {})
        if isinstance(training, dict):
            loss_type = str(training.get("loss", loss_type)).lower()
            label_smoothing = float(training.get("label_smoothing", label_smoothing))
        label_smoothing = float(config.get("label_smoothing", label_smoothing))

    if is_one_hot_loss(config):
        if loss_type not in ("ce", "sparse_categorical_crossentropy", "categorical_crossentropy", "cce"):
            raise ValueError(f"Tipo de loss no soportado: {loss_type!r}.")
        return tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)

    if loss_type in ("ce", "sparse_categorical_crossentropy"):
        return tf.keras.losses.SparseCategoricalCrossentropy()

    raise ValueError(
        f"Tipo de loss no soportado: {loss_type!r}. "
        f"Solo se permite 'ce', 'sparse_categorical_crossentropy' o 'categorical_crossentropy'."
    )
