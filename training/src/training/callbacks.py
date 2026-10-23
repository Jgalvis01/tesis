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
import numpy as np
import time
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score


class ValMacroMetrics(tf.keras.callbacks.Callback):
    """Compute selection metrics before the other callbacks inspect ``logs``."""

    def __init__(self, val_ds, y_val, mel_idx=4):
        super().__init__()
        self.val_ds = val_ds
        self.y_val = np.asarray(y_val)
        self.mel_idx = mel_idx

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        predictions = self.model.predict(self.val_ds, verbose=0)
        labels = np.argmax(predictions, axis=1)
        logs["val_macro_f1"] = float(f1_score(
            self.y_val, labels, average="macro", zero_division=0
        ))
        logs["val_bal_acc"] = float(balanced_accuracy_score(self.y_val, labels))
        logs["val_mel_recall"] = float(recall_score(
            self.y_val == self.mel_idx, labels == self.mel_idx, zero_division=0
        ))


class EpochTimer(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self._started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["sec_per_epoch"] = time.perf_counter() - self._started


class DelayedEarlyStopping(tf.keras.callbacks.EarlyStopping):
    """Do not stop before the configured minimum number of epochs."""

    def __init__(self, min_epochs=0, **kwargs):
        super().__init__(**kwargs)
        self.min_epochs = int(min_epochs)

    def on_epoch_end(self, epoch, logs=None):
        super().on_epoch_end(epoch, logs)
        if epoch + 1 < self.min_epochs:
            self.wait = 0
            self.stopped_epoch = 0


def generate_run_id(architecture: str) -> str:
    """
    Genera un ID único para la corrida de entrenamiento.

    Formato: <architecture>_<YYYYMMDD_HHMMSS>
    Ejemplo: densenet121_20260916_164200
    """
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{architecture}_{timestamp}"


def build_callbacks(config: dict, run_id: str, experiments_dir: str = 'experiments',
                    val_ds=None, y_val=None, mel_idx=4) -> list:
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
    if val_ds is not None and y_val is not None:
        callbacks.append(ValMacroMetrics(val_ds, y_val, mel_idx=mel_idx))
    callbacks.append(EpochTimer())

    # ── ModelCheckpoint ────────────────────────────────────────────────
    ckpt_conf = config.get('checkpoint', {})
    checkpoint_path = run_dir / 'best_model.keras'
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=ckpt_conf.get('monitor', 'val_macro_f1'),
            mode=ckpt_conf.get('mode', 'max'),
            save_best_only=True,
            verbose=1
        )
    )

    # ── EarlyStopping ──────────────────────────────────────────────────
    es_conf = config.get('early_stopping', {})
    callbacks.append(
        DelayedEarlyStopping(
            monitor=es_conf.get('monitor', 'val_loss'),
            mode=es_conf.get('mode', 'min'),
            patience=es_conf.get('patience', 10),
            min_epochs=es_conf.get('min_epochs', 0),
            restore_best_weights=True,
            verbose=1
        )
    )

    # ── Learning-rate schedule ────────────────────────────────────────
    if config.get('lr_schedule', 'plateau') == 'cosine_warmup':
        start_lr = float(config.get('lr_start', 1e-5))
        peak_lr = float(config.get('lr_peak', config.get('learning_rate', 1e-4)))
        end_lr = float(config.get('lr_end', 1e-6))
        warmup_epochs = max(int(config.get('warmup_epochs', 2)), 1)
        epochs = max(int(config.get('epochs', 1)), 1)

        def cosine_schedule(epoch, _):
            if epoch < warmup_epochs:
                return start_lr + (peak_lr - start_lr) * (
                    epoch / warmup_epochs
                )
            progress = min(
                (epoch - warmup_epochs) / max(epochs - warmup_epochs - 1, 1),
                1.0,
            )
            return end_lr + (peak_lr - end_lr) * (
                1 + np.cos(np.pi * progress)
            ) / 2

        callbacks.append(tf.keras.callbacks.LearningRateScheduler(
            cosine_schedule, verbose=1
        ))
    else:
        lr_conf = config.get('reduce_lr', {})
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=lr_conf.get('monitor', 'val_loss'),
                mode=lr_conf.get('mode', 'auto'),
                factor=lr_conf.get('factor', 0.5),
                patience=lr_conf.get('patience', 4),
                min_lr=lr_conf.get('min_lr', 1e-7),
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
                    label_map: dict = None, hw_info: dict = None,
                    metadata: dict = None):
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
    if metadata:
        run_metadata.update(metadata)

    config_path = run_dir / 'run_config.json'
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(run_metadata, f, indent=4, ensure_ascii=False, default=str)
