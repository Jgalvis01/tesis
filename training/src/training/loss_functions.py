"""
Funciones de pérdida para el entrenamiento.

Por defecto usa SparseCategoricalCrossentropy (las etiquetas son
enteros, no one-hot). Punto de extensión para Focal Loss si se
decide probar más adelante.
"""

import tensorflow as tf


def get_loss(config: dict = None) -> tf.keras.losses.Loss:
    """
    Retorna la función de pérdida configurada.

    Args:
        config: Diccionario de configuración (opcional).
                Podría incluir 'loss_type': 'focal' en el futuro.

    Returns:
        Instancia de tf.keras.losses.Loss.
    """
    loss_type = 'sparse_categorical_crossentropy'
    if config:
        loss_type = config.get('loss_type', loss_type)

    if loss_type == 'sparse_categorical_crossentropy':
        return tf.keras.losses.SparseCategoricalCrossentropy()
    elif loss_type == 'focal':
        return _focal_loss()
    else:
        raise ValueError(f"Tipo de loss no soportado: {loss_type}")


def _focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    """
    Focal Loss para clases desbalanceadas.
    Punto de extensión — no se usa por defecto.

    Reduce la contribución de ejemplos fáciles y enfoca el
    entrenamiento en los difíciles.
    """
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)

        # One-hot para indexar probabilidades
        num_classes = tf.shape(y_pred)[-1]
        y_true_one_hot = tf.one_hot(tf.squeeze(y_true), num_classes)

        # Probabilidad de la clase correcta
        p_t = tf.reduce_sum(y_true_one_hot * y_pred, axis=-1)

        # Focal weight
        focal_weight = alpha * tf.pow(1.0 - p_t, gamma)

        # Cross entropy
        ce = -tf.math.log(p_t)

        return tf.reduce_mean(focal_weight * ce)

    return focal_loss_fn
