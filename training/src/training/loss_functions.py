"""
Funciones de pérdida para el entrenamiento.

Usa exclusivamente SparseCategoricalCrossentropy (las etiquetas son enteros).
Focal Loss fue retirada y archivada en archive/focal_loss.py tras el diagnóstico E1_B.
"""

import tensorflow as tf


def get_loss(config: dict | None = None) -> tf.keras.losses.Loss:
    """
    Retorna la función de pérdida SparseCategoricalCrossentropy.

    Args:
        config: Diccionario de configuración (opcional). Solo se admite
                'ce' o 'sparse_categorical_crossentropy'.

    Returns:
        Instancia de tf.keras.losses.SparseCategoricalCrossentropy.
    """
    loss_type = "sparse_categorical_crossentropy"
    if config:
        loss_type = config.get("loss_type", config.get("loss", loss_type))
        training = config.get("training", {})
        if isinstance(training, dict):
            loss_type = training.get("loss", loss_type)

    if loss_type in ("ce", "sparse_categorical_crossentropy"):
        return tf.keras.losses.SparseCategoricalCrossentropy()
    raise ValueError(
        f"Tipo de loss no soportado: {loss_type!r}. "
        f"Solo se permite 'ce' / 'sparse_categorical_crossentropy'."
    )
