"""
Builder para ResNet50 con cabezal de clasificación multiclase.

Instancia ResNet50 preentrenada en ImageNet sin top,
le agrega el cabezal personalizado (GAP + Dropout + Dense + Softmax)
definido en la arquitectura de entrenamiento (sección 3.1).

Cambios v2 (2026-09-24):
- Cabezal: Dense(128) → Dense(256). ResNet50 produce 2048 features
  tras el GAP; comprimir a 128 (16×) era excesivamente agresivo.
  256 reduce a 8× manteniendo más capacidad de discriminación.
- Fine-tuning: conv5_block → conv4_block (descongelar stages 4+5,
  ~30% del backbone), alineado con la estrategia de DenseNet121 v2.
"""

import tensorflow as tf


def build(input_shape: tuple, n_classes: int) -> tf.keras.Model:
    """
    Construye el modelo ResNet50 + cabezal de clasificación.

    Args:
        input_shape: Forma de entrada (ej. (224, 224, 3)).
        n_classes: Número de clases de salida (7 para HAM10000).

    Returns:
        tf.keras.Model compilable con backbone + cabezal.
    """
    base_model = tf.keras.applications.resnet50.ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    # Opcional: la asignación de nombre se elimina por compatibilidad con Keras 2.10

    inputs = tf.keras.Input(shape=input_shape)
    # Cabezal de clasificación
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)  # Aumentado de 128→256: 2048→256 (8×) en lugar de 2048→128 (16×)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(
        n_classes, activation='softmax', dtype='float32'
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    """
    Extrae el backbone (ResNet50) del modelo completo.
    El backbone es la primera capa del modelo funcional.
    """
    # En la construcción, base_model.input == model.input
    # y el backbone es el primer layer con nombre 'resnet50'
    for layer in model.layers:
        if layer.name == 'resnet50':
            return layer
    # Fallback: retornar por estructura
    raise ValueError("No se encontró el backbone ResNet50 en el modelo.")


def get_preprocess_fn():
    """
    Retorna la función de preprocesamiento específica de ResNet50.

    ResNet50 usa formato Caffe: BGR, centrado por media de ImageNet
    sin división por desviación estándar.
    """
    return tf.keras.applications.resnet50.preprocess_input


def get_unfreeze_prefix() -> str:
    """
    Retorna el prefijo de las capas del último stage residual a descongelar.

    ResNet50 tiene 5 stages (conv1..conv5). Descongelar desde 'conv4_block'
    abarca los stages 4 y 5 (~30% del backbone). Esto permite mayor
    adaptación a texturas dermatoscópicas que la versión anterior
    (solo conv5_block). Alineado con la estrategia de DenseNet121 v2.
    """
    return "conv4_block"
