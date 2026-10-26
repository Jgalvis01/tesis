"""
Arquitectura CNN-BiLSTM entrenada desde cero (5 bloques Conv-BN-ReLU-MaxPool + 49 tokens BiLSTM).
"""

import tensorflow as tf


def _per_image_standardization(images: tf.Tensor) -> tf.Tensor:
    return tf.image.per_image_standardization(images)


def build(
    input_shape: tuple = (224, 224, 3),
    n_classes: int = 7,
    filters: tuple = (32, 64, 128, 256, 256),
    lstm_units: int = 128,
    dense_units: int = 128,
    dropout: float = 0.3,
    n_clinical: int = 0,
) -> tf.keras.Model:
    keras = tf.keras
    layers = keras.layers
    image = keras.Input(shape=input_shape, name="image")
    x = image
    for filters_count in filters:
        x = layers.Conv2D(filters_count, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)

    h, w, c = x.shape[1], x.shape[2], x.shape[3]
    if h * w != 49:
        raise ValueError(f"CNN-BiLSTM expects 49 spatial tokens, got {h * w}")
    x = layers.Reshape((h * w, int(c)), name="spatial_tokens")(x)
    x = layers.Bidirectional(
        layers.LSTM(lstm_units, return_sequences=True), name="bilstm"
    )(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation="relu")(x)

    inputs = image
    if n_clinical:
        clinical = keras.Input(shape=(n_clinical,), name="abcd")
        clinical_features = layers.Dense(32, activation="relu")(clinical)
        clinical_features = layers.Dropout(0.2)(clinical_features)
        x = layers.Concatenate()([x, clinical_features])
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        inputs = [image, clinical]

    output = layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, output, name="cnn_bilstm")


def get_preprocess_fn():
    return _per_image_standardization


def get_base_model(model):
    return None


def get_unfreeze_prefix():
    return ""
