"""CNN-BiLSTM architecture used to reproduce the paper's image model."""

import tensorflow as tf


def build(
    input_shape=(224, 224, 3), n_classes=7, filters=(32, 64, 128, 256, 256),
    lstm_units=128, dense_units=128, dropout=0.3, n_clinical=0
):
    keras = tf.keras
    layers = keras.layers
    image = keras.Input(shape=input_shape, name="image")
    x = image
    for filters_count in filters:
        x = layers.Conv2D(filters_count, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)
    spatial = x.shape[1] * x.shape[2]
    if spatial != 49:
        raise ValueError(f"CNN-BiLSTM expects 49 spatial tokens, got {spatial}")
    x = layers.Reshape((49, int(x.shape[-1])), name="spatial_tokens")(x)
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
    return tf.image.per_image_standardization


def get_base_model(model):
    return None


def get_unfreeze_prefix():
    return ""
