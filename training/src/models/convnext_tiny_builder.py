"""
Builder para ConvNeXtTiny con cabezal de clasificación multiclase (GAP + Dense 256).

Usa `include_preprocessing=True` en ConvNeXtTiny y `preprocess_fn` identidad,
recibiendo entradas en [0, 255]. En Fase 2 congela solo BatchNorm; las LayerNorm se entrenan.
"""

import tensorflow as tf


def _identity_preprocess(x):
    return tf.identity(x)


def build(input_shape: tuple = (384, 384, 3), n_classes: int = 7) -> tf.keras.Model:
    base_model = tf.keras.applications.ConvNeXtTiny(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape,
        include_preprocessing=True,
    )

    inputs = tf.keras.Input(shape=input_shape, name='image')
    x = base_model(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(
        n_classes, activation='softmax', dtype='float32'
    )(x)

    return tf.keras.Model(inputs=inputs, outputs=outputs, name='convnext_tiny_classifier')


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if 'convnext' in layer.name.lower() or isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("No se encontró el backbone ConvNeXtTiny en el modelo.")


def get_preprocess_fn():
    return _identity_preprocess


def get_unfreeze_prefix() -> str:
    return "all_except_bn"


def get_unfreeze_config(model: tf.keras.Model, bn_trainable: bool = False):
    base = get_base_model(model)
    base.trainable = True
    trainable, frozen = [], []
    for layer in base.layers:
        is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
        layer.trainable = bool(bn_trainable or not is_bn)
        if hasattr(layer, 'layers'):
            for sub in layer.layers:
                sub.trainable = bool(
                    bn_trainable or not isinstance(sub, tf.keras.layers.BatchNormalization)
                )
        (trainable if layer.trainable else frozen).append(layer.name)
    return trainable, frozen

