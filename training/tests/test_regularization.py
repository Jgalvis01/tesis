"""
Pruebas en CPU para Adenda v3.1 (Parte 1 — Ronda de regularización):
1. Forma y valor del loss con label smoothing (`pretrained_v1_ls`: `CategoricalCrossentropy(label_smoothing=0.1)`
   sobre etiquetas one-hot, pesos de muestra `sqrt_balanced`, `SparseClassRecall` y `AdamW`).
2. Rangos del aumento en `pretrained_v1_aug` y fracción del área del parche de borrado aleatorio
   estrictamente en [5%, 20%] por imagen en `train`.
3. Determinismo de `val` (sin aumento, idéntico bit a bit entre iteraciones).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf
import yaml

from src.data.dataset_loader import CLASS_ORDER, DatasetLoader
from src.training.loss_functions import get_loss, is_one_hot_loss
from src.training.trainer import SparseClassRecall, Trainer


RECIPES_DIR = Path(__file__).resolve().parents[1] / "config" / "recipes"


def _create_tiny_processed_dataset(base_dir: Path, n_per_class: int = 3):
    processed_dir = base_dir / "processed" / "ham10000"
    split_rows = []

    for cls_idx, cls_name in enumerate(CLASS_ORDER):
        cls_dir = processed_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img_id = f"ISIC_{cls_idx:02d}_{i:02d}"
            # Imagen uniforme gris claro (valor 200) para poder medir exactamente el parche borrado (valor 0)
            arr = np.full((224, 224, 3), 200, dtype=np.uint8)
            png_bytes = tf.io.encode_png(arr).numpy()
            (cls_dir / f"{img_id}.png").write_bytes(png_bytes)
            split_name = ("train", "val", "test")[i % 3]
            split_rows.append({
                "image_id": img_id,
                "lesion_id": f"HAM_{cls_idx:02d}_{i:02d}",
                "dx": cls_name,
                "split": split_name,
            })

    split_csv = base_dir / "split.csv"
    pd.DataFrame(split_rows).to_csv(split_csv, index=False)
    return processed_dir, split_csv


def test_label_smoothing_loss_shape_value_and_one_hot_recall():
    ls_cfg = yaml.safe_load((RECIPES_DIR / "pretrained_v1_ls.yaml").read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load((RECIPES_DIR / "pretrained_v1.yaml").read_text(encoding="utf-8"))

    assert is_one_hot_loss(ls_cfg) is True
    assert is_one_hot_loss(base_cfg) is False

    loss_ls = get_loss(ls_cfg)
    loss_ce_no_ls = tf.keras.losses.CategoricalCrossentropy(label_smoothing=0.0)

    assert isinstance(loss_ls, tf.keras.losses.CategoricalCrossentropy)
    assert pytest.approx(float(loss_ls.label_smoothing), rel=1e-6) == 0.1

    # Predicciones casi seguras (0.94 en la clase correcta, 0.01 en las otras 6)
    y_int = tf.constant([0, 4, 5, 2], dtype=tf.int32)
    y_onehot = tf.one_hot(y_int, depth=7, dtype=tf.float32)
    y_pred = tf.constant([
        [0.94, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.01, 0.94, 0.01, 0.01],
        [0.01, 0.01, 0.01, 0.01, 0.01, 0.94, 0.01],
        [0.01, 0.01, 0.94, 0.01, 0.01, 0.01, 0.01],
    ], dtype=tf.float32)

    val_ls = loss_ls(y_onehot, y_pred)
    val_no_ls = loss_ce_no_ls(y_onehot, y_pred)

    assert val_ls.shape == ()
    assert float(val_ls.numpy()) > float(val_no_ls.numpy()) > 0.0

    # Valor analítico esperado con label_smoothing=0.1 y K=7:
    # q_true = 1*(1-0.1) + 0.1/7 = 0.9142857, q_other = 0.1/7 = 0.0142857
    q_true = 0.9 + 0.1 / 7.0
    q_other = 0.1 / 7.0
    expected_ls = -(q_true * np.log(0.94) + 6.0 * q_other * np.log(0.01))
    assert pytest.approx(float(val_ls.numpy()), rel=1e-4) == expected_ls

    # SparseClassRecall debe dar el mismo resultado con etiquetas enteras 1D y one-hot 2D
    rec_int = SparseClassRecall(class_id=4, name="recall_mel_int")
    rec_oh = SparseClassRecall(class_id=4, name="recall_mel_oh")
    rec_int.update_state(y_int, y_pred)
    rec_oh.update_state(y_onehot, y_pred)
    assert pytest.approx(float(rec_int.result().numpy()), rel=1e-6) == 1.0
    assert pytest.approx(float(rec_oh.result().numpy()), rel=1e-6) == 1.0

    # Verificar que el optimizador de pretrained_v1_ls es AdamW con weight_decay=1e-4
    dummy_model = tf.keras.Sequential([tf.keras.layers.Input(shape=(4,)), tf.keras.layers.Dense(7, activation="softmax")])
    trainer = Trainer(dummy_model, None, ls_cfg, None)
    opt = trainer._build_optimizer(1e-4, ls_cfg["phase1"])
    assert isinstance(opt, tf.keras.optimizers.AdamW)
    assert pytest.approx(float(opt.weight_decay), rel=1e-6) == 1e-4


def test_augmentation_ranges_random_erasing_area_and_val_determinism(tmp_path):
    processed_dir, split_csv = _create_tiny_processed_dataset(tmp_path, n_per_class=3)
    aug_cfg = yaml.safe_load((RECIPES_DIR / "pretrained_v1_aug.yaml").read_text(encoding="utf-8"))

    # Verificar parámetros declarados en la receta pretrained_v1_aug.yaml
    aug_params = aug_cfg["augmentation_online"]
    assert aug_params["zoom"] == 0.2
    assert aug_params["rotation_deg"] == 30.0
    assert aug_params["brightness"] == 0.2
    assert aug_params["contrast"] == 0.2
    assert aug_params["random_erasing"]["enabled"] is True
    assert aug_params["random_erasing"]["area_range"] == [0.05, 0.20]

    # 1. Medición directa de _apply_random_erasing_batch sobre lote constante (valor 200.0):
    # la fracción de píxeles puestos a 0.0 por imagen debe caer siempre en [0.05, 0.20]
    cfg_full = dict(aug_cfg)
    cfg_full.update({
        "seed": 42,
        "architecture": "mobilenetv3",
        "data_dir": str(processed_dir),
        "data_mode": "class_folders",
        "batch_size": 7,
        "split": {"protocol": "grouped", "csv": str(split_csv), "seed": 42},
    })
    loader = DatasetLoader(
        cfg_full,
        preprocess_fn=tf.keras.applications.mobilenet_v3.preprocess_input,
    )
    const_batch = tf.fill([32, 224, 224, 3], 200.0)
    erased_batch = loader._apply_random_erasing_batch(const_batch, 224, 224, area_min=0.05, area_max=0.20).numpy()

    for i in range(erased_batch.shape[0]):
        zero_mask = np.all(erased_batch[i] == 0.0, axis=-1)
        erased_fraction = float(zero_mask.mean())
        assert 0.05 <= erased_fraction <= 0.20, (
            f"Imagen {i}: fracción borrada {erased_fraction:.4f} fuera de [0.05, 0.20]"
        )

    # 2. Pipeline completo de train + val con DatasetLoader:
    # En mobilenetv3, preprocess_input es identidad en [0, 255]; train debe mantenerse en [0.0, 255.0]
    train_ds, val_ds, _ = loader.build()
    x_train, y_train, sw_train = next(iter(train_ds))
    assert x_train.shape == (7, 224, 224, 3)
    assert float(tf.reduce_min(x_train).numpy()) >= 0.0
    assert float(tf.reduce_max(x_train).numpy()) <= 255.0
    assert sw_train.shape == (7,)

    # 3. Determinismo estricto de val: dos pasadas consecutivas deben ser idénticas bit a bit y sin parche borrado
    val_pass_1 = [(x.numpy(), y.numpy()) for x, y in val_ds]
    val_pass_2 = [(x.numpy(), y.numpy()) for x, y in val_ds]
    assert len(val_pass_1) == len(val_pass_2) == 1
    np.testing.assert_array_equal(val_pass_1[0][0], val_pass_2[0][0])
    np.testing.assert_array_equal(val_pass_1[0][1], val_pass_2[0][1])
    # Ningún píxel en val debe haber sido borrado a 0 (imagen original era 200)
    assert float(val_pass_1[0][0].min()) == 200.0
