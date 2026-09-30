"""
Cálculo de pesos por clase para compensar desbalance.

Wrapper sobre sklearn.utils.class_weight.compute_class_weight.

Se aplica sobre y_train (las etiquetas del set de entrenamiento
ya incluyendo imágenes aumentadas si use_augmented=true), de modo
que los pesos reflejan la distribución real con la que el modelo
va a entrenar.
"""

import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def compute_weights(y_train: np.ndarray) -> dict:
    """
    Calcula pesos por clase inversamente proporcionales a su frecuencia.

    Args:
        y_train: Array de etiquetas numéricas del set de entrenamiento.

    Returns:
        Diccionario {class_index: weight} listo para model.fit(class_weight=...).
    """
    classes = np.unique(y_train)

    weights = compute_class_weight(
        class_weight='balanced',
        classes=classes,
        y=y_train
    )

    return dict(zip(classes.astype(int), weights))
