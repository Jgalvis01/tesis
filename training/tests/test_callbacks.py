"""
Pruebas para B5:
- Ningún callback usa mode="auto" en el código activo.
- ValMacroMetrics va primero e inyecta `val_macro_f1`, `val_bal_acc`, `val_mel_recall` en `logs`.
- ModelCheckpoint, EarlyStopping (con start_from_epoch) y ReduceLROnPlateau usan monitor="val_macro_f1", mode="max".
"""

import subprocess
from pathlib import Path
import numpy as np
import pytest
import tensorflow as tf

from src.training.callbacks import (
    ValMacroMetrics,
    DelayedEarlyStopping,
    build_callbacks,
)


def test_no_mode_auto_in_callbacks_code():
    repo_root = Path(__file__).resolve().parents[2]
    res = subprocess.run(
        ["git", "grep", "-n", 'mode.*"auto"\\|mode.*\'auto\'', "--", "training/src/training/callbacks.py"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.stdout.strip() == "", f"Se encontró mode='auto' en callbacks.py:\n{res.stdout}"


def test_build_callbacks_order_and_modes(tmp_path):
    x = np.random.uniform(size=(8, 16)).astype(np.float32)
    y = np.array([0, 1, 2, 3, 4, 5, 6, 4], dtype=np.int32)
    val_ds = tf.data.Dataset.from_tensor_slices((x, y)).batch(4)

    cfg = {
        "lr_schedule": "plateau",
        "checkpoint": {"monitor": "val_macro_f1", "mode": "max"},
        "early_stopping": {
            "monitor": "val_macro_f1",
            "mode": "max",
            "patience": 15,
            "start_from_epoch": 20,
        },
        "reduce_lr": {
            "monitor": "val_macro_f1",
            "mode": "max",
            "factor": 0.3,
            "patience": 4,
        },
        "csv_logger": True,
        "tensorboard": False,
    }
    cbs = build_callbacks(cfg, "unit_run", experiments_dir=str(tmp_path), val_ds=val_ds, y_val=y, mel_idx=4)

    assert isinstance(cbs[0], ValMacroMetrics), "ValMacroMetrics debe ser el primer callback"

    ckpt = next(c for c in cbs if isinstance(c, tf.keras.callbacks.ModelCheckpoint))
    es = next(c for c in cbs if isinstance(c, DelayedEarlyStopping))
    rlr = next(c for c in cbs if isinstance(c, tf.keras.callbacks.ReduceLROnPlateau))

    assert ckpt.monitor == "val_macro_f1"
    assert ckpt.mode == "max"
    assert es.monitor == "val_macro_f1"
    assert es.mode == "max"
    assert es.start_from_epoch == 20
    assert rlr.monitor == "val_macro_f1"
    assert rlr.mode == "max"

    # Verificar que ValMacroMetrics inyecta las 3 llaves en logs
    inputs = tf.keras.Input(shape=(16,))
    outputs = tf.keras.layers.Dense(7, activation="softmax")(inputs)
    dummy_model = tf.keras.Model(inputs, outputs)
    cbs[0].set_model(dummy_model)
    logs = {}
    cbs[0].on_epoch_end(0, logs)
    assert {"val_macro_f1", "val_bal_acc", "val_mel_recall"}.issubset(logs.keys())


def test_build_callbacks_rejects_mode_auto(tmp_path):
    bad_cfg = {
        "checkpoint": {"monitor": "val_macro_f1", "mode": "auto"},
    }
    with pytest.raises(ValueError, match="mode='max'"):
        build_callbacks(bad_cfg, "bad_run", experiments_dir=str(tmp_path))

