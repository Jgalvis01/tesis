"""DenseNet121 feature map followed by a spatial BiLSTM classifier."""

import tensorflow as tf


def build(input_shape=(224, 224, 3), n_classes=7, n_clinical=0):
    base = tf.keras.applications.densenet.DenseNet121(
        weights="imagenet", include_top=False, input_shape=input_shape
    )
    image = tf.keras.Input(shape=input_shape, name="image")
    x = base(image, training=False)
    x = tf.keras.layers.Reshape((49, int(x.shape[-1])), name="spatial_tokens")(x)
    x = tf.keras.layers.Bidirectional(
        tf.keras.layers.LSTM(128, return_sequences=True), name="bilstm"
    )(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Flatten()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    inputs = image
    if n_clinical:
        clinical = tf.keras.Input(shape=(n_clinical,), name="abcd")
        c = tf.keras.layers.Dense(32, activation="relu")(clinical)
        c = tf.keras.layers.Dropout(0.2)(c)
        x = tf.keras.layers.Concatenate()([x, c])
        x = tf.keras.layers.Dense(64, activation="relu")(x)
        inputs = [image, clinical]
    output = tf.keras.layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    return tf.keras.Model(inputs, output, name="densenet121_bilstm")


def get_base_model(model):
    return next(layer for layer in model.layers if layer.name == "densenet121")


def get_preprocess_fn():
    return tf.keras.applications.densenet.preprocess_input


def get_unfreeze_prefix():
    return "all_except_bn"


def get_unfreeze_config(model):
    base = get_base_model(model)
    trainable, frozen = [], []
    for layer in base.layers:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
        (trainable if layer.trainable else frozen).append(layer.name)
    return trainable, frozen
