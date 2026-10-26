"""
DenseNet121 + proyección Conv2D(256, 1)->BN->ReLU + cabeza BiLSTM sobre 49 tokens espaciales.
"""

import tensorflow as tf


def build(input_shape: tuple = (224, 224, 3), n_classes: int = 7, n_clinical: int = 0) -> tf.keras.Model:
    layers = tf.keras.layers
    base = tf.keras.applications.densenet.DenseNet121(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    image = tf.keras.Input(shape=input_shape, name="image")
    x = base(image)
    x = layers.Conv2D(256, 1, padding="same", name="proj_conv")(x)
    x = layers.BatchNormalization(name="proj_bn")(x)
    x = layers.ReLU(name="proj_relu")(x)

    h, w, c = x.shape[1], x.shape[2], x.shape[3]
    if h * w != 49:
        raise ValueError(f"DenseNet121-BiLSTM expects 49 spatial tokens, got {h * w}")
    x = layers.Reshape((h * w, int(c)), name="spatial_tokens")(x)
    x = layers.Bidirectional(
        layers.LSTM(128, return_sequences=True), name="bilstm"
    )(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(128, activation="relu")(x)

    inputs = image
    if n_clinical:
        clinical = tf.keras.Input(shape=(n_clinical,), name="abcd")
        c_feat = layers.Dense(32, activation="relu")(clinical)
        c_feat = layers.Dropout(0.2)(c_feat)
        x = layers.Concatenate()([x, c_feat])
        x = layers.Dense(64, activation="relu")(x)
        inputs = [image, clinical]

    output = layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, output, name="densenet121_bilstm")


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    for layer in model.layers:
        if layer.name == "densenet121" or isinstance(layer, tf.keras.Model):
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
