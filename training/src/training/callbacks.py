"""
Construcción de callbacks, schedule cosine_warmup y persistencia de run_config.json.

Reglas estrictas (Fase B5, B6, B12):
- Ningún callback puede usar el modo automático de Keras; todos usan monitor='val_macro_f1', mode='max'.
- `ValMacroMetrics` se ejecuta siempre en primer lugar para inyectar `val_macro_f1`,
  `val_bal_acc` y `val_mel_recall` en `logs` antes de `ModelCheckpoint`, `EarlyStopping` y `ReduceLROnPlateau`.
- `make_cosine_warmup_schedule` implementa el calentamiento lineal y decaimiento coseno determinístico.
"""

import os
import sys
import json
import time
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score


class ValMacroMetrics(tf.keras.callbacks.Callback):
    """Calcula e inyecta métricas macro de validación antes de que actúen los demás callbacks."""

    def __init__(self, val_ds, y_val=None, mel_idx=4, save_probs_path: str | Path | None = None):
        super().__init__()
        self.val_ds = val_ds
        self.y_val = np.asarray(y_val) if y_val is not None else None
        self.mel_idx = int(mel_idx) if mel_idx is not None else 4
        self.save_probs_path = Path(save_probs_path) if save_probs_path else None
        self.last_probabilities = None
        self.last_weights = None

    def _ensure_y_val(self):
        if self.y_val is None and self.val_ds is not None:
            raw = np.concatenate([batch[1].numpy() for batch in self.val_ds])
            self.y_val = np.argmax(raw, axis=-1).astype(np.int32) if raw.ndim == 2 else raw.astype(np.int32)
        elif self.y_val is not None and np.asarray(self.y_val).ndim == 2:
            self.y_val = np.argmax(self.y_val, axis=-1).astype(np.int32)

    def on_epoch_end(self, epoch, logs=None):
        logs = logs if logs is not None else {}
        self._ensure_y_val()
        predictions = self.model.predict(self.val_ds, verbose=0)
        self.last_probabilities = predictions
        self.last_weights = self.model.get_weights()
        labels = np.argmax(predictions, axis=1)
        logs["val_macro_f1"] = float(f1_score(
            self.y_val, labels, average="macro", zero_division=0
        ))
        logs["val_bal_acc"] = float(balanced_accuracy_score(self.y_val, labels))
        logs["val_mel_recall"] = float(recall_score(
            self.y_val == self.mel_idx, labels == self.mel_idx, zero_division=0
        ))
        if self.save_probs_path is not None:
            self.save_probs_path.parent.mkdir(parents=True, exist_ok=True)
            np.save(self.save_probs_path, predictions)


class EpochTimer(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None):
        self._started = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        if logs is not None:
            logs["sec_per_epoch"] = time.perf_counter() - self._started


class DelayedEarlyStopping(tf.keras.callbacks.EarlyStopping):
    """Respeta start_from_epoch / min_epochs antes de activar la paciencia de parada."""

    def __init__(self, min_epochs=0, start_from_epoch=None, **kwargs):
        effective_start = int(start_from_epoch if start_from_epoch is not None else min_epochs)
        super().__init__(start_from_epoch=effective_start, **kwargs)
        self.min_epochs = effective_start

    def on_epoch_end(self, epoch, logs=None):
        super().on_epoch_end(epoch, logs)
        if epoch < self.min_epochs:
            self.wait = 0
            self.stopped_epoch = 0
            self.model.stop_training = False


def make_cosine_warmup_schedule(
    lr_start: float,
    lr_peak: float,
    lr_end: float,
    warmup_epochs: int,
    total_epochs: int,
):
    """
    Construye una función de learning rate con warmup lineal y decaimiento coseno:
    - época 0 = lr_start
    - época warmup_epochs = lr_peak
    - última época (total_epochs - 1) = lr_end
    - estrictamente creciente en [0, warmup_epochs] y decreciente en [warmup_epochs, total_epochs - 1].
    """
    lr_start = float(lr_start)
    lr_peak = float(lr_peak)
    lr_end = float(lr_end)
    warmup_epochs = max(int(warmup_epochs), 1)
    total_epochs = max(int(total_epochs), warmup_epochs + 2)

    def schedule(epoch: int, _current_lr: float = 0.0) -> float:
        if epoch <= 0:
            return lr_start
        if epoch < warmup_epochs:
            return float(lr_start + (lr_peak - lr_start) * (epoch / warmup_epochs))
        if epoch == warmup_epochs:
            return lr_peak
        cosine_steps = max(total_epochs - warmup_epochs - 1, 1)
        progress = min((epoch - warmup_epochs) / cosine_steps, 1.0)
        return float(lr_end + 0.5 * (lr_peak - lr_end) * (1.0 + np.cos(np.pi * progress)))

    return schedule


def generate_run_id(architecture: str) -> str:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return f"{architecture}_{timestamp}"


def _validate_callback_mode(name: str, mode: str) -> str:
    if mode != "max":
        raise ValueError(
            f"Callback {name} debe usar mode='max' sobre val_macro_f1 (recibido mode={mode!r})."
        )
    return mode


def build_callbacks(
    config: dict,
    run_id: str,
    experiments_dir: str = 'experiments',
    val_ds=None,
    y_val=None,
    mel_idx=4,
) -> list:
    """
    Construye la lista de callbacks garantizando:
    1. ValMacroMetrics primero.
    2. ModelCheckpoint, EarlyStopping (con start_from_epoch) y ReduceLROnPlateau/CosineWarmup
       con monitor='val_macro_f1' y mode='max'.
    """
    run_dir = Path(experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    callbacks = []
    if val_ds is not None:
        callbacks.append(ValMacroMetrics(val_ds, y_val, mel_idx=mel_idx))
    callbacks.append(EpochTimer())

    # ── ModelCheckpoint ────────────────────────────────────────────────
    ckpt_conf = config.get('checkpoint', {})
    ckpt_monitor = ckpt_conf.get('monitor', 'val_macro_f1')
    ckpt_mode = _validate_callback_mode('ModelCheckpoint', ckpt_conf.get('mode', 'max'))
    checkpoint_path = run_dir / 'best_model.keras'
    callbacks.append(
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(checkpoint_path),
            monitor=ckpt_monitor,
            mode=ckpt_mode,
            save_best_only=True,
            verbose=0,
        )
    )

    # ── EarlyStopping ──────────────────────────────────────────────────
    es_conf = config.get('early_stopping', {})
    es_monitor = es_conf.get('monitor', 'val_macro_f1')
    es_mode = _validate_callback_mode('EarlyStopping', es_conf.get('mode', 'max'))
    start_from_epoch = int(
        es_conf.get('start_from_epoch', es_conf.get('min_epochs', 0))
    )
    callbacks.append(
        DelayedEarlyStopping(
            monitor=es_monitor,
            mode=es_mode,
            patience=int(es_conf.get('patience', 15)),
            min_delta=float(es_conf.get('min_delta', 0.001)),
            start_from_epoch=start_from_epoch,
            restore_best_weights=True,
            verbose=0,
        )
    )

    # ── Learning-rate schedule ────────────────────────────────────────
    lr_schedule_type = config.get('lr_schedule', 'plateau')
    if lr_schedule_type == 'cosine_warmup':
        start_lr = float(config.get('lr_start', 1e-5))
        peak_lr = float(config.get('lr_peak', config.get('learning_rate', 5e-5)))
        end_lr = float(config.get('lr_end', 1e-6))
        warmup_epochs = max(int(config.get('warmup_epochs', 2)), 1)
        epochs = max(int(config.get('epochs', 40)), warmup_epochs + 2)
        cosine_fn = make_cosine_warmup_schedule(
            lr_start=start_lr,
            lr_peak=peak_lr,
            lr_end=end_lr,
            warmup_epochs=warmup_epochs,
            total_epochs=epochs,
        )
        callbacks.append(
            tf.keras.callbacks.LearningRateScheduler(cosine_fn, verbose=0)
        )
    elif lr_schedule_type != 'none':
        lr_conf = config.get('reduce_lr', {})
        rlr_monitor = lr_conf.get('monitor', 'val_macro_f1')
        rlr_mode = _validate_callback_mode('ReduceLROnPlateau', lr_conf.get('mode', 'max'))
        callbacks.append(
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor=rlr_monitor,
                mode=rlr_mode,
                factor=float(lr_conf.get('factor', 0.3)),
                patience=int(lr_conf.get('patience', 4)),
                min_lr=float(lr_conf.get('min_lr', 1e-7)),
                verbose=0,
            )
        )

    # ── CSVLogger ──────────────────────────────────────────────────────
    if config.get('csv_logger', True):
        csv_path = run_dir / 'training_log.csv'
        callbacks.append(tf.keras.callbacks.CSVLogger(str(csv_path)))

    # ── TensorBoard ────────────────────────────────────────────────────
    if config.get('tensorboard', True):
        tb_dir = run_dir / 'tensorboard'
        callbacks.append(
            tf.keras.callbacks.TensorBoard(
                log_dir=str(tb_dir),
                histogram_freq=0,
                write_graph=False,
            )
        )

    return callbacks


def _get_git_commit() -> str:
    try:
        res = subprocess.run(
            ['git', 'rev-parse', 'HEAD'],
            capture_output=True, text=True, timeout=5, check=False,
            cwd=Path(__file__).resolve().parents[2],
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _get_nvidia_driver() -> str:
    try:
        res = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=5, check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except Exception:
        pass
    return "unknown"


def save_run_config(
    config: dict,
    run_id: str,
    experiments_dir: str = 'experiments',
    label_map: dict = None,
    hw_info: dict = None,
    metadata: dict = None,
) -> Path:
    """
    Persiste `run_config.json` con todos los campos requeridos por B12:
    commit git, hash del split, receta, semilla, versiones TF/Keras/driver,
    parámetros (totales y entrenables) y `checkpoint_path`.
    """
    run_dir = Path(experiments_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    metadata = metadata or {}

    split_hash = metadata.get('split_hash')
    if not split_hash:
        split_csv = config.get('split', {}).get('csv')
        if split_csv:
            p = Path(split_csv)
            if not p.is_absolute():
                p = (Path(__file__).resolve().parents[2] / p).resolve()
            if p.exists():
                from src.utils.hashing import compute_file_hash
                split_hash = compute_file_hash(p)

    seed = int(metadata.get('seed', config.get('seed', 42)))
    recipe = str(metadata.get('recipe', config.get('recipe_name', 'default')))
    total_params = int(metadata.get('total_params', 0))
    trainable_params = int(metadata.get('trainable_params', 0))
    checkpoint_path = metadata.get('checkpoint_path', str((run_dir / 'best_model.keras').resolve()))

    driver_version = (
        (hw_info or {}).get('driver_version')
        or metadata.get('driver_version')
        or _get_nvidia_driver()
    )

    run_metadata = {
        'run_id': run_id,
        'timestamp': datetime.now().isoformat(),
        'git_commit': metadata.get('git_commit') or _get_git_commit(),
        'split_hash': split_hash,
        'protocol': metadata.get('protocol', config.get('split', {}).get('protocol', 'grouped')),
        'recipe': recipe,
        'seed': seed,
        'versions': {
            'python': sys.version.split()[0],
            'tensorflow': tf.__version__,
            'keras': tf.keras.__version__,
            'driver': driver_version,
        },
        'parameters': {
            'total': total_params,
            'trainable': trainable_params,
        },
        'total_params': total_params,
        'trainable_params': trainable_params,
        'checkpoint_path': checkpoint_path,
        'config': config,
    }
    if label_map:
        run_metadata['label_map'] = label_map
    if hw_info:
        run_metadata['hardware'] = {
            'gpu_names': hw_info.get('gpu_names', []),
            'mixed_precision': hw_info.get('mixed_precision', False),
            'driver_version': driver_version,
        }
    for k, v in metadata.items():
        if k not in run_metadata:
            run_metadata[k] = v

    config_path = run_dir / 'run_config.json'
    with open(config_path, 'w', encoding='utf-8') as f:
        json.dump(run_metadata, f, indent=4, ensure_ascii=False, default=str)
    return config_path
