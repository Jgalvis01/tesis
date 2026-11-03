"""
Prueba B13 (`@pytest.mark.slow`):
Sobreajuste controlado sobre 64 imágenes reales de train (sin aumento ni pesos de clase),
alcanzando accuracy de train >= 0.95 en <= 50 épocas para cada una de las 5 arquitecturas.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import tensorflow as tf

from src.data.dataset_loader import DatasetLoader, CLASS_ORDER
from src.models import (
    densenet121_builder,
    resnet50_builder,
    mobilenetv3_builder,
    densenet121_bilstm_builder,
    cnn_bilstm_builder,
    efficientnetv2s_builder,
    convnext_tiny_builder,
)
from src.training.trainer import Trainer
from src.utils.seeds import fix_seeds


BUILDERS = {
    "densenet121": (densenet121_builder, 1e-4),
    "resnet50": (resnet50_builder, 1e-4),
    "mobilenetv3": (mobilenetv3_builder, 2e-4),
    "densenet121_bilstm": (densenet121_bilstm_builder, 2e-4),
    "cnn_bilstm": (cnn_bilstm_builder, 1e-3),
}


class _StopAtTargetAcc(tf.keras.callbacks.Callback):
    def __init__(self, target: float = 0.95):
        super().__init__()
        self.target = target

    def on_epoch_end(self, epoch, logs=None):
        acc = (logs or {}).get("accuracy", 0.0)
        if acc >= self.target:
            self.model.stop_training = True


def _load_64_train_df() -> tuple[pd.DataFrame, dict]:
    training_dir = Path(__file__).resolve().parents[1]
    data_dir = (training_dir / "../preprocessing/data/processed/ham10000").resolve()
    split_csv = training_dir / "splits" / "ham10000_grouped_seed42.csv"
    split_df = pd.read_csv(split_csv)
    sub_df = split_df[split_df["split"] == "train"]

    parts = []
    per_cls = 64 // len(CLASS_ORDER)
    for cls in CLASS_ORDER:
        cls_df = sub_df[sub_df["dx"] == cls]
        parts.append(cls_df.sample(n=min(len(cls_df), per_cls), random_state=42))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < 64:
        rem = sub_df[~sub_df["image_id"].isin(sampled["image_id"])]
        sampled = pd.concat([sampled, rem.sample(n=64 - len(sampled), random_state=42)], ignore_index=True)
    train_split = sampled.sample(frac=1.0, random_state=42).head(64).reset_index(drop=True)

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    train_split["path"] = train_split["image_id"].map(lambda i: str(data_dir / f"{i}.png"))
    train_split["label"] = train_split["dx"]
    train_split["label_idx"] = train_split["dx"].map(label_map)
    train_split["id"] = train_split["image_id"]

    cfg = {
        "data_dir": str(data_dir),
        "metadata_csv": str((training_dir / "../preprocessing/data/raw/ham10000/HAM10000_metadata.csv").resolve()),
        "split": {"csv": str(split_csv), "protocol": "grouped"},
        "batch_size": 16,
        "seed": 42,
        "cache_in_memory": True,
    }
    return train_split, cfg


@pytest.mark.slow
@pytest.mark.parametrize("arch_name", list(BUILDERS.keys()))
def test_overfit_64_images_all_architectures(arch_name):
    tf.keras.backend.clear_session()
    fix_seeds(42)

    builder, lr = BUILDERS[arch_name]
    train_df, cfg = _load_64_train_df()
    loader = DatasetLoader(cfg, preprocess_fn=builder.get_preprocess_fn())
    loader.label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    ds = loader._build_dataset(
        train_df,
        batch_size=16,
        shuffle=False,
        augment=False,
        sample_weights=None,
        split_name="train_overfit64",
    )

    model = builder.build((224, 224, 3), 7)
    base = builder.get_base_model(model)
    if base is not None:
        trainer = Trainer(model, base, cfg, builder)
        trainer._selective_unfreeze("all_except_bn", bn_trainable=False)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    history = model.fit(
        ds,
        epochs=50,
        callbacks=[_StopAtTargetAcc(0.95)],
        verbose=0,
    )

    accs = [float(a) for a in history.history["accuracy"]]
    losses = [float(l) for l in history.history["loss"]]
    best_acc = max(accs)
    epochs_ran = len(accs)

    results_path = Path(__file__).resolve().parents[1] / "experiments" / "overfit_b13_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    existing = {}
    if results_path.exists():
        try:
            existing = json.loads(results_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    existing[arch_name] = {
        "epochs_ran": epochs_ran,
        "best_train_accuracy": best_acc,
        "final_train_accuracy": accs[-1],
        "initial_train_loss": losses[0],
        "final_train_loss": losses[-1],
        "passed": bool(best_acc >= 0.95 and epochs_ran <= 50),
    }
    results_path.write_text(json.dumps(existing, indent=2), encoding="utf-8")

    assert best_acc >= 0.95, (
        f"{arch_name}: no alcanzó accuracy >= 0.95 en <= 50 épocas (max={best_acc:.4f}, final_loss={losses[-1]:.4f})"
    )


BUILDERS_384 = {
    "efficientnetv2s": (efficientnetv2s_builder, 1e-4),
    "convnext_tiny": (convnext_tiny_builder, 1e-4),
}


@pytest.mark.slow
@pytest.mark.parametrize("arch_name", list(BUILDERS_384.keys()))
def test_overfit_64_images_384_new_architectures(arch_name):
    """
    Adenda v6.0 §3:
    Sobreajuste de 64 imágenes de train a 384x384 con accuracy >= 0.95 para efficientnetv2s y convnext_tiny.
    """
    tf.keras.backend.clear_session()
    fix_seeds(42)

    builder, lr = BUILDERS_384[arch_name]
    training_dir = Path(__file__).resolve().parents[1]
    data_dir_384 = (training_dir / "../preprocessing/data/processed_384/ham10000").resolve()

    train_df, cfg = _load_64_train_df()
    train_df["path"] = train_df["image_id"].map(lambda i: str(data_dir_384 / f"{i}.png"))
    cfg["data_dir"] = str(data_dir_384)
    cfg["input_size"] = 384

    loader = DatasetLoader(cfg, preprocess_fn=builder.get_preprocess_fn())
    loader.label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    ds = loader._build_dataset(
        train_df,
        batch_size=16,
        shuffle=False,
        augment=False,
        sample_weights=None,
        split_name="train_overfit64_384",
    )

    model = builder.build((384, 384, 3), 7)
    base = builder.get_base_model(model)
    trainer = Trainer(model, base, cfg, builder)
    trainer._selective_unfreeze("all_except_bn", bn_trainable=False)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    history = model.fit(
        ds,
        epochs=50,
        callbacks=[_StopAtTargetAcc(0.95)],
        verbose=0,
    )

    accs = [float(a) for a in history.history["accuracy"]]
    losses = [float(l) for l in history.history["loss"]]
    best_acc = max(accs)
    assert best_acc >= 0.95, (
        f"{arch_name} (384): no alcanzó accuracy >= 0.95 en <= 50 épocas (max={best_acc:.4f}, final_loss={losses[-1]:.4f})"
    )

