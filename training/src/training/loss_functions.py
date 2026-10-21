"""
Funciones de pérdida para el entrenamiento.

Por defecto usa SparseCategoricalCrossentropy (las etiquetas son
enteros, no one-hot). Punto de extensión para Focal Loss si se
decide probar más adelante.
"""

import tensorflow as tf


class SparseFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, name="sparse_focal"):
        super().__init__(name=name, reduction="sum_over_batch_size")
        self.gamma = float(gamma)

    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        y_pred = tf.clip_by_value(
            y_pred, tf.keras.backend.epsilon(), 1.0 - tf.keras.backend.epsilon()
        )
        p_true = tf.gather(y_pred, y_true, batch_dims=1)
        ce = -tf.math.log(p_true)
        return tf.pow(1.0 - p_true, self.gamma) * ce

    def get_config(self):
        return {"gamma": self.gamma, **super().get_config()}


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
    gamma = 2.0
    if config:
        loss_type = config.get('loss_type', config.get('loss', loss_type))
        gamma = config.get('focal_gamma', gamma)
        training = config.get('training', {})
        loss_type = training.get('loss', loss_type)
        gamma = training.get('focal_gamma', gamma)

    if loss_type == 'sparse_categorical_crossentropy':
        return tf.keras.losses.SparseCategoricalCrossentropy()
    elif loss_type in ('focal', 'sparse_focal'):
        return SparseFocalLoss(gamma=gamma)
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
