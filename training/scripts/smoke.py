"""
Prueba de humo B14 (`scripts/smoke.py`):
Ejecuta 2 épocas sobre 256 imágenes reales de train (y 64 de val) por cada una de las
5 arquitecturas, verificando que no haya errores y que la pérdida baje en la época 2.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAINING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_DIR))

import numpy as np
import pandas as pd
import tensorflow as tf

from src.data.dataset_loader import DatasetLoader, CLASS_ORDER
from src.data.class_weights import weights_vector
from src.models import (
    densenet121_builder,
    resnet50_builder,
    mobilenetv3_builder,
    densenet121_bilstm_builder,
    cnn_bilstm_builder,
    efficientnetv2s_builder,
    convnext_tiny_builder,
)
from src.training.callbacks import ValMacroMetrics
from src.training.trainer import Trainer, SparseClassRecall
from src.utils.gpu import setup_gpu
from src.utils.seeds import fix_seeds


ARCHITECTURES = [
    ("densenet121", densenet121_builder, 1e-4),
    ("resnet50", resnet50_builder, 1e-4),
    ("mobilenetv3", mobilenetv3_builder, 1e-4),
    ("densenet121_bilstm", densenet121_bilstm_builder, 1e-4),
    ("cnn_bilstm", cnn_bilstm_builder, 5e-4),
]

ARCHITECTURES_384 = [
    ("densenet121", densenet121_builder, 1e-4),
    ("mobilenetv3", mobilenetv3_builder, 1e-4),
    ("efficientnetv2s", efficientnetv2s_builder, 1e-4),
    ("convnext_tiny", convnext_tiny_builder, 1e-4),
]

ALL_ARCH_MAP = {
    "densenet121": ("densenet121", densenet121_builder, 1e-4),
    "resnet50": ("resnet50", resnet50_builder, 1e-4),
    "mobilenetv3": ("mobilenetv3", mobilenetv3_builder, 1e-4),
    "densenet121_bilstm": ("densenet121_bilstm", densenet121_bilstm_builder, 1e-4),
    "cnn_bilstm": ("cnn_bilstm", cnn_bilstm_builder, 5e-4),
    "efficientnetv2s": ("efficientnetv2s", efficientnetv2s_builder, 1e-4),
    "convnext_tiny": ("convnext_tiny", convnext_tiny_builder, 1e-4),
}


def _stratified_sample(sub_df: pd.DataFrame, n_total: int, seed: int = 42) -> pd.DataFrame:
    per_cls = max(1, n_total // len(CLASS_ORDER))
    parts = []
    for cls in CLASS_ORDER:
        cls_df = sub_df[sub_df["dx"] == cls]
        k = min(len(cls_df), per_cls)
        parts.append(cls_df.sample(n=k, random_state=seed))
    sampled = pd.concat(parts, ignore_index=True)
    if len(sampled) < n_total:
        rem = sub_df[~sub_df["image_id"].isin(sampled["image_id"])]
        extra = rem.sample(n=min(len(rem), n_total - len(sampled)), random_state=seed)
        sampled = pd.concat([sampled, extra], ignore_index=True)
    return sampled.sample(frac=1.0, random_state=seed).head(n_total).reset_index(drop=True)


def _prepare_subset_dfs(n_train: int = 256, n_val: int = 64, input_size: int = 224):
    folder = "processed_384" if input_size == 384 else "processed"
    data_dir = (TRAINING_DIR / f"../preprocessing/data/{folder}/ham10000").resolve()
    split_csv = TRAINING_DIR / "splits" / "ham10000_grouped_seed42.csv"
    df = pd.read_csv(split_csv)
    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}

    def _format(sub_df: pd.DataFrame) -> pd.DataFrame:
        out = sub_df.copy().reset_index(drop=True)
        out["path"] = out["image_id"].map(lambda i: str(data_dir / f"{i}.png"))
        out["label"] = out["dx"]
        out["label_idx"] = out["dx"].map(label_map)
        out["id"] = out["image_id"]
        return out

    train_df = _format(_stratified_sample(df[df["split"] == "train"], n_train, seed=42))
    val_df = _format(_stratified_sample(df[df["split"] == "val"], n_val, seed=42))
    cfg = {
        "data_dir": str(data_dir),
        "metadata_csv": str((TRAINING_DIR / "../preprocessing/data/raw/ham10000/HAM10000_metadata.csv").resolve()),
        "split": {"csv": str(split_csv), "protocol": "grouped"},
        "input_size": input_size,
        "input_shape": [input_size, input_size, 3],
        "batch_size": 32,
        "seed": 42,
        "cache_in_memory": True,
        "mixed_precision": "true",
    }
    return train_df, val_df, label_map, cfg


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke test de arquitecturas")
    parser.add_argument("--input-size", type=int, default=224, help="Resolución de entrada (224 o 384)")
    parser.add_argument("--archs", type=str, default=None, help="Lista de arquitecturas separadas por coma")
    args = parser.parse_args()

    input_size = int(args.input_size)
    if args.archs:
        arch_list = [ALL_ARCH_MAP[a.strip()] for a in args.archs.split(",") if a.strip()]
    elif input_size == 384:
        arch_list = ARCHITECTURES_384
    else:
        arch_list = ARCHITECTURES

    train_df, val_df, label_map, cfg = _prepare_subset_dfs(256, 64, input_size=input_size)
    setup_gpu(cfg)

    results = {}
    all_ok = True

    for arch_name, builder, lr in arch_list:
        tf.keras.backend.clear_session()
        fix_seeds(42)
        t0 = time.perf_counter()

        loader = DatasetLoader(cfg, preprocess_fn=builder.get_preprocess_fn())
        loader.label_map = label_map
        loader.mel_class_index = label_map["mel"]

        # Verificar pipeline completo con aumento y pesos en train
        y_all_train = pd.read_csv(cfg["split"]["csv"])
        y_all_train = y_all_train[y_all_train["split"] == "train"]["dx"].map(label_map).values
        w_vec = weights_vector(y_all_train, len(label_map), mode="sqrt_balanced")

        train_ds = loader._build_dataset(
            train_df, batch_size=32, shuffle=True, augment=True,
            sample_weights=w_vec, split_name="train"
        )
        val_ds = loader._build_dataset(
            val_df, batch_size=32, shuffle=False, augment=False,
            sample_weights=None, split_name="val"
        )

        model = builder.build((input_size, input_size, 3), len(label_map))
        base = builder.get_base_model(model)
        if base is not None:
            # Probar en modo fine-tuning (all_except_bn) para validar flujo de gradientes completo
            trainer = Trainer(model, base, cfg, builder)
            trainer._selective_unfreeze(builder.get_unfreeze_prefix(), bn_trainable=False)

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=lr, clipnorm=1.0),
            loss=tf.keras.losses.SparseCategoricalCrossentropy(),
            metrics=[
                tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy"),
                SparseClassRecall(class_id=label_map["mel"], name="recall_mel"),
            ],
        )

        val_cb = ValMacroMetrics(val_ds, val_df["label_idx"].values, mel_idx=label_map["mel"])
        history = model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=2,
            callbacks=[val_cb],
            verbose=2,
        )

        losses = [float(x) for x in history.history["loss"]]
        val_f1s = [float(x) for x in history.history.get("val_macro_f1", [0.0, 0.0])]
        elapsed = time.perf_counter() - t0
        loss_decreased = len(losses) == 2 and np.isfinite(losses[0]) and np.isfinite(losses[1]) and (losses[1] < losses[0])

        results[arch_name] = {
            "loss_epoch_1": losses[0],
            "loss_epoch_2": losses[1],
            "loss_decreased": bool(loss_decreased),
            "val_macro_f1_epoch_2": val_f1s[-1],
            "elapsed_sec": round(elapsed, 2),
        }
        status = "PASS" if loss_decreased else "FAIL"
        print(
            f"[SMOKE {status}] {arch_name}: loss {losses[0]:.4f} -> {losses[1]:.4f} "
            f"| val_macro_f1={val_f1s[-1]:.4f} ({elapsed:.1f}s)"
        )
        if not loss_decreased:
            all_ok = False

    out_name = "smoke_384_results.json" if input_size == 384 else "smoke_b14_results.json"
    out_path = TRAINING_DIR / "experiments" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    if not all_ok:
        print("SMOKE TEST FAILED", file=sys.stderr)
        return 1

    print(f"SMOKE TEST PASSED (all {len(arch_list)} architectures at {input_size}x{input_size})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
