"""
Implementaciones históricas de Focal Loss archivadas tras el diagnóstico E1_B.
No importar en el flujo activo; el entrenamiento oficial utiliza SparseCategoricalCrossentropy.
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


def _focal_loss(gamma: float = 2.0, alpha: float = 0.25):
    """Focal Loss histórica para clases desbalanceadas."""
    def focal_loss_fn(y_true, y_pred):
        y_true = tf.cast(y_true, tf.int32)
        y_pred = tf.clip_by_value(y_pred, 1e-7, 1.0 - 1e-7)
        num_classes = tf.shape(y_pred)[-1]
        y_true_one_hot = tf.one_hot(tf.squeeze(y_true), num_classes)
        p_t = tf.reduce_sum(y_true_one_hot * y_pred, axis=-1)
        focal_weight = alpha * tf.pow(1.0 - p_t, gamma)
        ce = -tf.math.log(p_t)
        return tf.reduce_mean(focal_weight * ce)

    return focal_loss_fn

