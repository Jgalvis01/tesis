"""
Builder para DenseNet121 con cabezal de clasificación multiclase (GAP + Dense 256).
"""

import tensorflow as tf


def build(input_shape: tuple = (224, 224, 3), n_classes: int = 7) -> tf.keras.Model:
    base_model = tf.keras.applications.densenet.DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape,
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

    return tf.keras.Model(inputs=inputs, outputs=outputs, name='densenet121_classifier')


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if layer.name == 'densenet121' or isinstance(layer, tf.keras.Model):
            return layer
    raise ValueError("No se encontró el backbone DenseNet121 en el modelo.")


def get_preprocess_fn():
    return tf.keras.applications.densenet.preprocess_input


def get_unfreeze_prefix() -> str:
    return "all_except_bn"


def get_unfreeze_config(model: tf.keras.Model, bn_trainable: bool = False):
    base = get_base_model(model)
    base.trainable = True
    trainable, frozen = [], []
    for layer in base.layers:
        layer.trainable = bool(
            bn_trainable or not isinstance(layer, tf.keras.layers.BatchNormalization)
        )
        (trainable if layer.trainable else frozen).append(layer.name)
    return trainable, frozen
