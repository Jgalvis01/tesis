"""
Construcción de callbacks para el entrenamiento.

Los callbacks se construyen a partir de la configuración YAML.
Cada corrida genera un run_id único que se usa para organizar
checkpoints, logs CSV y TensorBoard en experiments/<run_id>/.
"""

import os
import json
from datetime import datetime
from pathlib import Path

import tensorflow as tf


def generate_run_id(architecture: str) -> str:
    """
    Genera un ID único para la corrida de entrenamiento.

    Formato: <architecture>_<YYYYMMDD_HHMMSS>
    Ejemplo: densenet121_20260916_164200
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{architecture}_{timestamp}"


def build_callbacks(config: dict, run_id: str, experiments_dir: str = 'experiments') -> list:
    """
    Construye la lista de callbacks según la configuración YAML.

    Args:
        config: Sección 'callbacks' del training_config.yaml.
        run_id: Identificador de la corrida (ej. 'densenet121_20260916_164200').
        experiments_dir: Directorio raíz de experimentos.

    Returns:
        Lista de tf.keras.callbacks.Callback.
    """
    run_dir = Path(experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    callbacks = []

    # ── EarlyStopping ──────────────────────────────────────────────────
    es_conf = config.get('early_stopping', {})
    callbacks.append(
        tf.keras.callbacks.EarlyStopping(
            monitor=es_conf.get('monitor', 'val_loss'),
            mode=es_conf.get('mode', 'min'),
            patience=es_conf.get('patience', 10),
            restore_best_weights=True,
            verbose=1
        )
    )

    # ── ReduceLROnPlateau ──────────────────────────────────────────────
    lr_conf = config.get('reduce_lr', {})
    callbacks.append(
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor=lr_conf.get('monitor', 'val_loss'),
            factor=lr_conf.get('factor', 0.5),
            patience=lr_conf.get('patience', 4),
            min_lr=lr_conf.get('min_lr', 1e-7),
            verbose=1
        )
    )

    # ── ModelCheckpoint ────────────────────────────────────────────────
    ckpt_conf = config.get('checkpoint', {})
    checkpoint_path = run_dir / 'best_model.keras'
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=ckpt_conf.get('monitor', 'val_loss'),
            mode=ckpt_conf.get('mode', 'min'),
            save_best_only=True,
            verbose=1
        )
    )

    # ── CSVLogger ──────────────────────────────────────────────────────
    if config.get('csv_logger', True):
        csv_path = run_dir / 'training_log.csv'
        callbacks.append(
            tf.keras.callbacks.CSVLogger(str(csv_path))
        )

    # ── TensorBoard ────────────────────────────────────────────────────
    if config.get('tensorboard', True):
        tb_dir = run_dir / 'tensorboard'
        callbacks.append(
            tf.keras.callbacks.TensorBoard(
                log_dir=str(tb_dir),
                histogram_freq=0,
                write_graph=False  # Reduce overhead en CPU
            )
        )

    return callbacks


def save_run_config(config: dict, run_id: str, experiments_dir: str = 'experiments',
                    label_map: dict = None, hw_info: dict = None):
    """
    Guarda la configuración completa de la corrida para reproducibilidad.

    Se guarda junto con los resultados del experimento para poder
    reproducir exactamente el entrenamiento.

    Args:
        config: Diccionario completo de training_config.yaml.
        run_id: Identificador de la corrida.
        experiments_dir: Directorio raíz de experimentos.
        label_map: Mapeo label → index (opcional).
        hw_info: Información del hardware (opcional).
    """
    run_dir = Path(experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    run_metadata = {
        'run_id': run_id,
        'timestamp': datetime.now().isoformat(),
        'config': config,
    }
    if label_map:
        run_metadata['label_map'] = label_map
    if hw_info:
        # Solo guardar info serializable
        run_metadata['hardware'] = {
            'gpu_names': hw_info.get('gpu_names', []),
            'mixed_precision': hw_info.get('mixed_precision', False),
        }

    config_path = run_dir / 'run_config.json'
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(run_metadata, f, indent=4, ensure_ascii=False, default=str)
