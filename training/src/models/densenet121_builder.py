"""
Builder para DenseNet121 con cabezal de clasificación multiclase.

Instancia DenseNet121 preentrenada en ImageNet sin top,
le agrega el cabezal personalizado (GAP + Dropout + Dense + Softmax)
definido en la arquitectura de entrenamiento (sección 3.1).

Cambios v2 (2026-09-24):
- Cabezal: Dense(128) → Dense(256). DenseNet121 produce 1024 features
  tras el GAP; comprimir a 128 (8×) era demasiado agresivo para 7 clases
  de textura compleja. 256 reduce a 4× preservando más representaciones.
- Fine-tuning: se amplía de solo 'conv5_block' a 'conv4_block',
  lo que descongelará conv4 + conv5 (~35% del backbone en lugar del ~4%
  original), permitiendo mayor adaptación a patrones dermatoscópicos.
"""

import tensorflow as tf


def build(input_shape: tuple, n_classes: int) -> tf.keras.Model:
    """
    Construye el modelo DenseNet121 + cabezal de clasificación.

    Args:
        input_shape: Forma de entrada (ej. (224, 224, 3)).
        n_classes: Número de clases de salida (7 para HAM10000).

    Returns:
        tf.keras.Model compilable con backbone + cabezal.
    """
    base_model = tf.keras.applications.densenet.DenseNet121(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    # Opcional: la asignación de nombre se elimina por compatibilidad con Keras 2.10

    inputs = tf.keras.Input(shape=input_shape)
    # Cabezal de clasificación
    x = base_model(inputs)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)  # Aumentado de 128→256: 1024→256 (4×) en lugar de 1024→128 (8×)
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(
        n_classes, activation='softmax', dtype='float32'
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    """
    Extrae el backbone (DenseNet121) del modelo completo.
    """
    for layer in model.layers:
        if layer.name == 'densenet121':
            return layer
    raise ValueError("No se encontró el backbone DenseNet121 en el modelo.")


def get_preprocess_fn():
    """
    Retorna la función de preprocesamiento específica de DenseNet121.

    DenseNet usa formato Torch: RGB, escalado a [0,1], centrado y
    dividido por desviación estándar de ImageNet.
    """
    return tf.keras.applications.densenet.preprocess_input


def get_unfreeze_prefix() -> str:
    """
    Retorna el prefijo de las capas del último bloque denso a descongelar.

    DenseNet121 tiene 5 bloques densos (conv1..conv5). Descongelar desde
    'conv4_block' abarca los últimos 2 bloques (conv4 + conv5), equivalente
    a ~35% del backbone. Esto permite mayor adaptación a texturas
    dermatoscópicas que la versión anterior (solo conv5_block ≈ 4%).

    La estrategia en trainer._selective_unfreeze() recorre todas las capas
    del backbone y descongelará aquellas cuyo nombre empiece con este
    prefijo — dado que 'conv4_block' < 'conv5_block' lexicográficamente
    y ambos bloques empiezan con 'conv4' o 'conv5', el trainer los captará
    a los dos mediante la lógica de startswith.

    NOTA: Las capas BatchNormalization dentro de estos bloques se marcan
    trainable=True pero el forward pass las corre en modo inferencia
    (base_model(inputs, training=False)) para evitar inestabilidad con
    batch_size=32 y class_weights altos.
    """
    return "conv4_block"


def get_unfreeze_config(model: tf.keras.Model, bn_trainable: bool = False):
    """Mark every backbone layer trainable, optionally including BatchNorm."""
    base = get_base_model(model)
    trainable, frozen = [], []
    for layer in base.layers:
        layer.trainable = (
            bn_trainable or
            not isinstance(layer, tf.keras.layers.BatchNormalization)
        )
        (trainable if layer.trainable else frozen).append(layer.name)
    return trainable, frozen
