"""
Builder para MobileNetV3Large con cabezal de clasificación multiclase.

Instancia MobileNetV3Large preentrenada en ImageNet sin top,
con include_preprocessing=False para evitar doble reescalado
(la normalización ya se aplica vía preprocess_input en dataset_loader.py).

Si el hardware personal no alcanza, MobileNetV3Small queda como
variante de respaldo sin cambiar el resto del diseño.

Cambios v2 (2026-09-24):
- Cabezal: Dense(128) → Dense(256) para mantener consistencia con
  DenseNet121 y ResNet50 v2 y mayor capacidad de discriminación.
- Fine-tuning: expanded_conv_14 → expanded_conv_12 para descongelar
  los últimos 3 bloques de expansión en lugar de 1.
"""

import tensorflow as tf


def build(input_shape: tuple, n_classes: int) -> tf.keras.Model:
    """
    Construye el modelo MobileNetV3Large + cabezal de clasificación.

    Args:
        input_shape: Forma de entrada (ej. (224, 224, 3)).
        n_classes: Número de clases de salida (7 para HAM10000).

    Returns:
        tf.keras.Model compilable con backbone + cabezal.
    """
    base_model = tf.keras.applications.MobileNetV3Large(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape,
        include_preprocessing=False
    )
    # Opcional: la asignación de nombre se elimina por compatibilidad con Keras 2.10

    inputs = tf.keras.Input(shape=input_shape)
    # Cabezal de clasificación
    x = base_model(inputs, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(256, activation='relu')(x)  # Aumentado de 128→256: mayor capacidad para 7 clases complejas
    x = tf.keras.layers.Dropout(0.2)(x)
    outputs = tf.keras.layers.Dense(
        n_classes, activation='softmax', dtype='float32'
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs)
    return model


def get_base_model(model: tf.keras.Model) -> tf.keras.Model:
    """
    Extrae el backbone (MobileNetV3Large) del modelo completo.
    """
    for layer in model.layers:
        if layer.name == 'MobilenetV3large' or 'mobilenetv3' in layer.name.lower():
            return layer
    raise ValueError("No se encontró el backbone MobileNetV3Large en el modelo.")


def get_preprocess_fn():
    """
    Retorna la función de preprocesamiento específica de MobileNetV3.

    MobileNetV3 espera píxeles en [-1, 1]: reescala de [0, 255] a [-1, 1].
    """
    return tf.keras.applications.mobilenet_v3.preprocess_input


def get_unfreeze_prefix() -> str:
    """
    Retorna el prefijo de las capas de los últimos bloques de expansión.

    Los últimos bloques de MobileNetV3Large en Keras usan el esquema
    'expanded_conv_N'. Descongelar desde 'expanded_conv_12' abarca los
    últimos 3 bloques (12, 13, 14), un mayor rango que la versión
    anterior (solo expanded_conv_14).

    NOTA: el prefijo exacto debe confirmarse con model.summary() en
    runtime, ya que la nomenclatura interna puede variar entre versiones
    de TensorFlow. El trainer._selective_unfreeze soporta múltiples
    prefijos por coma si es necesario ajustar.
    """
    return "expanded_conv_12"
