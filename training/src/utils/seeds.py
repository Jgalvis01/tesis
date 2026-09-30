"""
Fijación de semillas para reproducibilidad.

Fija semillas de Python, NumPy y TensorFlow para garantizar
resultados reproducibles entre ejecuciones.
"""

import os
import random
import logging

logger = logging.getLogger('training')


def fix_seeds(seed: int = 42):
    """
    Fija todas las semillas para reproducibilidad.

    Args:
        seed: Valor de la semilla (default: 42).
    """
    import numpy as np
    import tensorflow as tf

    # Python
    random.seed(seed)

    # Variable de entorno (algunas operaciones la usan)
    os.environ['PYTHONHASHSEED'] = str(seed)

    # NumPy
    np.random.seed(seed)

    # TensorFlow
    tf.random.set_seed(seed)

    # Determinismo de operaciones (puede reducir rendimiento)
    # Solo activar si la reproducibilidad exacta es crítica
    # tf.config.experimental.enable_op_determinism()

    logger.info(f"Semillas fijadas: {seed} (Python, NumPy, TensorFlow)")
