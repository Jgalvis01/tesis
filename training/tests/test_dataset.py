"""
Pruebas para B2 y B3 con PNGs sintéticos 224x224 en tmp_path:
- B2: DatasetLoader lee solo `processed/`; lanza ValueError si una ruta contiene `raw` o variantes offline.
- B3: Orden `cache -> shuffle -> batch -> augment -> float32 -> preprocess_fn -> sample_weight -> prefetch(2)`.
      Dos pasadas de val son idénticas; dos pasadas de train son distintas.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src.data.dataset_loader import DatasetLoader, CLASS_ORDER, validate_processed_path


def _create_synthetic_dataset(base_dir: Path, n_per_class: int = 3):
    processed_dir = base_dir / "processed" / "ham10000"
    split_rows = []
    rng = np.random.default_rng(123)

    for cls_idx, cls_name in enumerate(CLASS_ORDER):
        cls_dir = processed_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(n_per_class):
            img_id = f"ISIC_{cls_idx:02d}_{i:02d}"
            arr = rng.integers(10, 245, size=(224, 224, 3), dtype=np.uint8)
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


def test_loader_rejects_raw_and_offline_variant_paths(tmp_path):
    _, split_csv = _create_synthetic_dataset(tmp_path)

    # 1. Ruta con 'raw'
    raw_dir = tmp_path / "raw" / "ham10000"
    raw_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        DatasetLoader(
            {"data_dir": str(raw_dir), "split": {"csv": str(split_csv), "protocol": "grouped"}},
            preprocess_fn=lambda x: x,
        )

    # 2. Ruta con segmento de variantes offline ('aug' + 'mented')
    forbidden_name = "aug" + "mented"
    off_dir = tmp_path / forbidden_name / "ham10000"
    off_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        DatasetLoader(
            {"data_dir": str(off_dir), "split": {"csv": str(split_csv), "protocol": "grouped"}},
            preprocess_fn=lambda x: x,
        )

    # 3. Ruta fuera de 'processed/'
    other_dir = tmp_path / "other_folder" / "ham10000"
    other_dir.mkdir(parents=True)
    with pytest.raises(ValueError):
        validate_processed_path(other_dir / "ISIC_0001.png")


def test_pipeline_order_determinism_and_augmentation(tmp_path):
    processed_dir, split_csv = _create_synthetic_dataset(tmp_path, n_per_class=6)
    cfg = {
        "data_dir": str(processed_dir),
        "data_mode": "class_folders",
        "batch_size": 4,
        "seed": 42,
        "cache_in_memory": True,
        "class_weights": {"mode": "sqrt_balanced"},
        "split": {"csv": str(split_csv), "protocol": "grouped"},
        "augmentation_online": {
            "flip": "horizontal_and_vertical",
            "rotation_deg": 20,
            "zoom": 0.1,
            "brightness": 0.15,
            "contrast": 0.15,
            "fill_mode": "reflect",
        },
    }

    loader = DatasetLoader(cfg, preprocess_fn=tf.keras.applications.densenet.preprocess_input)
    train_ds, val_ds, test_ds = loader.build()

    # Verificar orden exacto de etapas (B3)
    assert loader.pipeline_stages["train"] == (
        "cache", "shuffle", "batch", "augment", "float32", "preprocess_fn", "sample_weight", "prefetch"
    )
    assert loader.pipeline_stages["val"] == (
        "cache", "batch", "float32", "preprocess_fn", "prefetch"
    )
    assert loader.pipeline_stages["test"] == (
        "cache", "batch", "float32", "preprocess_fn", "prefetch"
    )

    # Train incluye sample_weight (3 elementos por tupla) y val/test solo (x, y)
    train_batch = next(iter(train_ds))
    val_batch = next(iter(val_ds))
    assert len(train_batch) == 3
    assert len(val_batch) == 2
    assert train_batch[0].dtype == tf.float32
    assert val_batch[0].dtype == tf.float32

    # Dos pasadas de val deben ser idénticas al 100 %
    val_pass_1 = np.concatenate([b[0].numpy() for b in val_ds], axis=0)
    val_pass_2 = np.concatenate([b[0].numpy() for b in val_ds], axis=0)
    np.testing.assert_allclose(val_pass_1, val_pass_2, rtol=0, atol=0)

    # Dos pasadas de train deben ser distintas (shuffle + aumento estocástico)
    train_pass_1 = np.concatenate([b[0].numpy() for b in train_ds], axis=0)
    train_pass_2 = np.concatenate([b[0].numpy() for b in train_ds], axis=0)
    assert not np.allclose(train_pass_1, train_pass_2)


def test_input_size_384_batch_shape_and_disk_cache_fallback(tmp_path):
    """
    Adenda v6.0 §2:
    - Con input_size: 384, el loader lee de processed_384/ y el batch tiene forma (B, 384, 384, 3).
    - Si la RAM libre es menor de 8 GB, usa cache(filename) en disco.
    """
    processed_384_dir = tmp_path / "processed_384" / "ham10000"
    split_rows = []
    rng = np.random.default_rng(384)

    for cls_idx, cls_name in enumerate(CLASS_ORDER):
        cls_dir = processed_384_dir / cls_name
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(3):
            img_id = f"ISIC_{cls_idx:02d}_{i:02d}"
            arr = rng.integers(10, 245, size=(384, 384, 3), dtype=np.uint8)
            png_bytes = tf.io.encode_png(arr).numpy()
            (cls_dir / f"{img_id}.png").write_bytes(png_bytes)
            split_name = ("train", "val", "test")[i % 3]
            split_rows.append({
                "image_id": img_id,
                "lesion_id": f"HAM_{cls_idx:02d}_{i:02d}",
                "dx": cls_name,
                "split": split_name,
            })

    split_csv = tmp_path / "split_384.csv"
    pd.DataFrame(split_rows).to_csv(split_csv, index=False)

    # Pasar data_dir con 'processed' para verificar redirección automática a 'processed_384'
    legacy_dir = tmp_path / "processed" / "ham10000"
    cfg = {
        "data_dir": str(legacy_dir),
        "data_mode": "class_folders",
        "input_size": 384,
        "batch_size": 4,
        "seed": 42,
        "cache_in_memory": True,
        "class_weights": {"mode": "sqrt_balanced"},
        "split": {"csv": str(split_csv), "protocol": "grouped"},
    }
    loader = DatasetLoader(cfg, preprocess_fn=tf.identity)
    assert loader.input_size == 384
    assert loader.input_shape == (384, 384, 3)
    assert "processed_384" in loader.data_dir.parts

    train_ds, val_ds, _ = loader.build()
    x_train, y_train, sw_train = next(iter(train_ds))
    x_val, y_val = next(iter(val_ds))
    assert x_train.shape == (4, 384, 384, 3)
    assert x_val.shape == (4, 384, 384, 3)

    # Verificar fallback a cache en disco cuando RAM libre < 8 GB
    disk_cache_dir = tmp_path / "cache"
    cfg_low_ram = dict(cfg)
    cfg_low_ram["_simulated_free_ram_gb"] = 4.0
    cfg_low_ram["cache_dir"] = str(disk_cache_dir)
    loader_low = DatasetLoader(cfg_low_ram, preprocess_fn=tf.identity)
    _, val_ds_low, _ = loader_low.build()
    _ = next(iter(val_ds_low))
    assert loader_low.cache_mode == "disk"
    assert disk_cache_dir.exists()


