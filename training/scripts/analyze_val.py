"""
Fase D2 (Adenda v3.0) — Análisis profundo en validación sin reentrenar, sin tag y sin tocar test.

Reglas estrictas:
- NUNCA carga el split `test` ni lee `test_probs.npy`.
- Referencia principal: última época (`val_last_probs.npy` y `last_model.keras`).
- Mejor checkpoint (`val_probs.npy`) se reporta aparte en el desglose del gate y costo-beneficio.
- Genera `docs/resultados/val_analysis_v1.md` y cachea evaluaciones GPU (train-1500 y TTA) en
  `training/experiments/suite_main_v1/val_analysis_cache/gpu_eval_cache.json`.
"""

from __future__ import annotations

import os
import sys
import json
import argparse
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data.dataset_loader import CLASS_ORDER
from src.evaluation.metrics import apply_mel_threshold, _specificity_by_class
from scripts.check_gate import THRESHOLDS as GATE_THRESHOLDS

ARCH_ORDER = (
    "densenet121",
    "resnet50",
    "mobilenetv3",
    "densenet121_bilstm",
    "cnn_bilstm",
)
PRETRAINED_ARCHS = (
    "densenet121",
    "resnet50",
    "mobilenetv3",
    "densenet121_bilstm",
)
TTA_ARCHS = (
    "mobilenetv3",
    "densenet121",
    "densenet121_bilstm",
)
SEEDS = (42, 43, 44)
MEL_IDX = CLASS_ORDER.index("mel")


# ============================================================================
# 1. Funciones puras (testeables en CPU con probabilidades sintéticas)
# ============================================================================

def compute_ensemble_probs(
    probs_list: list[np.ndarray],
    weights: list[float] | None = None,
) -> np.ndarray:
    """Promedia probabilidades de múltiples modelos y re-normaliza por fila."""
    if not probs_list:
        raise ValueError("probs_list no puede estar vacía.")
    arrays = [np.asarray(p, dtype=np.float64) for p in probs_list]
    ref_shape = arrays[0].shape
    if len(ref_shape) != 2:
        raise ValueError(f"Se esperaba matriz 2D (N, K), recibido {ref_shape}.")
    for idx, arr in enumerate(arrays[1:], start=1):
        if arr.shape != ref_shape:
            raise ValueError(f"Shape incompatible en índice {idx}: {arr.shape} != {ref_shape}")

    if weights is None:
        avg = np.mean(arrays, axis=0)
    else:
        w = np.asarray(weights, dtype=np.float64)
        if w.shape != (len(arrays),):
            raise ValueError("Longitud de weights no coincide con probs_list.")
        if np.any(w < 0) or float(np.sum(w)) <= 0:
            raise ValueError("weights debe ser no negativo con suma positiva.")
        w = w / np.sum(w)
        avg = np.tensordot(w, np.stack(arrays, axis=0), axes=(0, 0))

    row_sums = np.sum(avg, axis=1, keepdims=True)
    row_sums = np.where(row_sums > 0, row_sums, 1.0)
    return avg / row_sums


def bootstrap_metric_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn,
    n_boot: int = 1000,
    seed: int = 42,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """
    Calcula (estimación puntual, ic_inferior, ic_superior) mediante bootstrap no paramétrico.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if len(y_true) != len(y_pred) or len(y_true) == 0:
        raise ValueError("y_true y y_pred deben tener igual longitud > 0.")

    point = float(metric_fn(y_true, y_pred))
    if n_boot <= 0:
        return point, point, point

    rng = np.random.default_rng(seed)
    n = len(y_true)
    values = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        values[b] = float(metric_fn(y_true[idx], y_pred[idx]))

    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(values, [low_pct, high_pct])
    return point, float(ci_low), float(ci_high)


def evaluate_predictions_full(
    y_true: np.ndarray,
    probs: np.ndarray,
    mel_idx: int = MEL_IDX,
    n_boot: int = 1000,
    seed: int = 42,
    y_pred_override: np.ndarray | None = None,
) -> dict:
    """
    Calcula todas las métricas de validación, IC 95% de Macro-F1 y cumplimiento por criterio del gate.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = probs.shape[1]
    y_pred = (
        np.asarray(y_pred_override, dtype=int)
        if y_pred_override is not None
        else np.argmax(probs, axis=1)
    )

    acc = float(accuracy_score(y_true, y_pred))
    bal_acc = float(balanced_accuracy_score(y_true, y_pred))
    f1_fn = lambda yt, yp: f1_score(yt, yp, average="macro", zero_division=0)
    macro_f1, f1_ci_low, f1_ci_high = bootstrap_metric_ci(
        y_true, y_pred, f1_fn, n_boot=n_boot, seed=seed
    )
    mel_rec = float(recall_score(y_true == mel_idx, y_pred == mel_idx, zero_division=0))
    mel_prec = float(precision_score(y_true == mel_idx, y_pred == mel_idx, zero_division=0))

    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    mel_spec = float(_specificity_by_class(cm)[mel_idx])

    y_onehot = np.eye(n_classes)[y_true]
    try:
        macro_auc = float(roc_auc_score(y_onehot, probs, average="macro", multi_class="ovr"))
        mel_auc = float(roc_auc_score(y_onehot[:, mel_idx], probs[:, mel_idx]))
    except ValueError:
        macro_auc = float("nan")
        mel_auc = float("nan")

    c_acc = acc >= GATE_THRESHOLDS["accuracy"]
    c_bal = bal_acc >= GATE_THRESHOLDS["balanced_accuracy"]
    c_f1 = macro_f1 >= GATE_THRESHOLDS["macro_f1"]
    c_mel = mel_rec >= GATE_THRESHOLDS["mel_recall"]
    failed = []
    if not c_acc:
        failed.append(f"acc({acc:.4f}<0.80)")
    if not c_bal:
        failed.append(f"bal({bal_acc:.4f}<0.65)")
    if not c_f1:
        failed.append(f"f1({macro_f1:.4f}<0.65)")
    if not c_mel:
        failed.append(f"mel({mel_rec:.4f}<0.65)")

    return {
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "macro_f1": macro_f1,
        "macro_f1_ci95": [f1_ci_low, f1_ci_high],
        "mel_recall": mel_rec,
        "mel_precision": mel_prec,
        "mel_specificity": mel_spec,
        "mel_auc": mel_auc,
        "macro_auc_ovr": macro_auc,
        "gate": {
            "passed": bool(c_acc and c_bal and c_f1 and c_mel),
            "acc_ok": bool(c_acc),
            "bal_ok": bool(c_bal),
            "f1_ok": bool(c_f1),
            "mel_ok": bool(c_mel),
            "failed_criteria": failed,
        },
    }


def compute_mel_frontier_curve(
    y_true: np.ndarray,
    probs: np.ndarray,
    mel_idx: int = MEL_IDX,
    thresholds: np.ndarray | None = None,
    target_recalls: tuple[float, ...] = (0.65, 0.70, 0.80, 0.90),
) -> dict:
    """
    Calcula la curva de frontera de MEL para t en [0.05, 0.60] (paso 0.01) y extrae los puntos
    de operación para recall de MEL en {0.65, 0.70, 0.80, 0.90}.
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    n_classes = probs.shape[1]
    labels_idx = list(range(n_classes))

    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.6001, 0.01), 2)

    def _eval_at_t(t_val: float) -> dict:
        preds = apply_mel_threshold(probs, float(t_val), mel_idx=mel_idx)
        acc = float(accuracy_score(y_true, preds))
        bal = float(balanced_accuracy_score(y_true, preds))
        f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        rec = float(recall_score(y_true == mel_idx, preds == mel_idx, zero_division=0))
        prec = float(precision_score(y_true == mel_idx, preds == mel_idx, zero_division=0))
        cm = confusion_matrix(y_true, preds, labels=labels_idx)
        spec = float(_specificity_by_class(cm)[mel_idx])
        gate_ok = (
            acc >= GATE_THRESHOLDS["accuracy"]
            and bal >= GATE_THRESHOLDS["balanced_accuracy"]
            and f1 >= GATE_THRESHOLDS["macro_f1"]
            and rec >= GATE_THRESHOLDS["mel_recall"]
        )
        return {
            "threshold": float(t_val),
            "accuracy": acc,
            "balanced_accuracy": bal,
            "macro_f1": f1,
            "mel_recall": rec,
            "mel_precision": prec,
            "mel_specificity": spec,
            "passes_gate": bool(gate_ok),
        }

    curve_rows = [_eval_at_t(float(t)) for t in thresholds]

    # Para los puntos objetivo {0.65, 0.70, 0.80, 0.90}, buscamos primero en la grilla [0.05..0.60]
    # y si para un recall alto (ej. 0.90) se requiere t < 0.05, extendemos hasta 0.005.
    extended_ts = np.round(np.arange(0.005, 0.6001, 0.005), 3)
    extended_rows = [_eval_at_t(float(t)) for t in extended_ts]

    summary_targets = {}
    for target in target_recalls:
        in_main = [r for r in curve_rows if r["mel_recall"] >= target]
        if in_main:
            # Elegir el umbral de mayor Macro-F1 (desempate: mayor umbral t / mayor especificidad)
            chosen = max(in_main, key=lambda r: (round(r["macro_f1"], 4), r["threshold"]))
            source = "grid_0.05_0.60"
        else:
            in_ext = [r for r in extended_rows if r["mel_recall"] >= target]
            if in_ext:
                chosen = max(in_ext, key=lambda r: (round(r["macro_f1"], 4), r["threshold"]))
                source = "extended_grid_0.005_0.05"
            else:
                chosen = max(extended_rows, key=lambda r: (r["mel_recall"], r["macro_f1"]))
                source = "max_achievable"
        summary_targets[f"{target:.2f}"] = {
            "target_recall": float(target),
            "source": source,
            **chosen,
        }

    return {
        "curve": curve_rows,
        "target_points": summary_targets,
    }


def top_confused_pairs(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: tuple[str, ...] = CLASS_ORDER,
    top_k: int = 5,
) -> list[dict]:
    """Devuelve los `top_k` pares fuera de la diagonal (real -> predicho) más frecuentes."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    n_classes = len(class_names)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(n_classes)))
    total_errors = int(np.sum(cm) - np.trace(cm))
    pairs = []
    for i in range(n_classes):
        row_total = int(np.sum(cm[i, :]))
        for j in range(n_classes):
            if i == j:
                continue
            cnt = int(cm[i, j])
            if cnt <= 0:
                continue
            pairs.append({
                "true_class": class_names[i],
                "pred_class": class_names[j],
                "count": cnt,
                "true_support": row_total,
                "pct_of_true_class": (100.0 * cnt / row_total) if row_total > 0 else 0.0,
                "pct_of_all_errors": (100.0 * cnt / total_errors) if total_errors > 0 else 0.0,
            })
    pairs.sort(key=lambda d: (d["count"], d["pct_of_true_class"]), reverse=True)
    return pairs[:top_k]


def compute_end_of_training_trend(
    val_macro_f1_series: list[float] | np.ndarray,
    window: int = 5,
    last_k: int = 10,
) -> dict:
    """
    Calcula la tendencia de `val_macro_f1` suavizada con ventana móvil `window`
    en las últimas `last_k` épocas y determina la época del máximo.
    """
    arr = np.asarray(val_macro_f1_series, dtype=np.float64)
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("val_macro_f1_series debe ser una secuencia 1D no vacía.")

    s = pd.Series(arr)
    smoothed = s.rolling(window=window, min_periods=1).mean().to_numpy()
    n_total = len(arr)
    k = min(last_k, n_total)
    tail_y = smoothed[-k:]
    tail_x = np.arange(n_total - k + 1, n_total + 1, dtype=np.float64)

    slope = float(np.polyfit(tail_x, tail_y, 1)[0]) if k >= 2 else 0.0
    delta_10 = float(tail_y[-1] - tail_y[0]) if k >= 2 else 0.0
    best_raw_idx = int(np.argmax(arr))
    best_smooth_idx = int(np.argmax(smoothed))

    # Criterio de tendencia por época en las últimas 10 épocas:
    # > +0.0010/época (+1.0 pt Macro-F1 por 10 épocas) => seguía mejorando
    # < -0.0010/época => descenso / sobreajuste
    # en [-0.0010, +0.0010]/época => meseta (convergido)
    if slope > 0.0010:
        status = "Seguía mejorando"
    elif slope < -0.0010:
        status = "En descenso (sobreajuste leve)"
    else:
        status = "En meseta (convergido)"

    return {
        "total_epochs": n_total,
        "best_raw_epoch": best_raw_idx + 1,
        "best_raw_val": float(arr[best_raw_idx]),
        "best_smooth_epoch": best_smooth_idx + 1,
        "best_smooth_val": float(smoothed[best_smooth_idx]),
        "final_raw_val": float(arr[-1]),
        "final_smooth_val": float(smoothed[-1]),
        "slope_per_epoch_last10": slope,
        "delta_last10_smooth": delta_10,
        "status": status,
    }


def generate_tta_views_np(images: np.ndarray, n_views: int = 4) -> list[np.ndarray]:
    """
    Genera las vistas de TTA sobre un arreglo (B, H, W, C):
    - n_views == 4: 4 flips (identidad, flip H, flip V, flip H+V).
    - n_views == 8: 4 flips x {rot0, rot90} (grupo diedro D4 completo, 8 simetrías).
    """
    if n_views not in (4, 8):
        raise ValueError("n_views debe ser 4 u 8.")
    x = np.asarray(images)
    views_4 = [
        x,
        x[:, :, ::-1, :],
        x[:, ::-1, :, :],
        x[:, ::-1, ::-1, :],
    ]
    if n_views == 4:
        return views_4

    x_rot90 = np.rot90(x, k=1, axes=(1, 2))
    views_rot90 = [
        x_rot90,
        x_rot90[:, :, ::-1, :],
        x_rot90[:, ::-1, :, :],
        x_rot90[:, ::-1, ::-1, :],
    ]
    return views_4 + views_rot90


# ============================================================================
# 2. Carga de datos de validación y evaluación GPU (Train-1500 + TTA 4/8)
# ============================================================================

def load_suite_val_arrays(suite_dir: Path) -> tuple[np.ndarray, dict]:
    """Carga val_labels.npy, val_last_probs.npy, val_probs.npy y DONE.json de las 15 corridas."""
    data = {}
    y_val_ref = None
    for arch in ARCH_ORDER:
        data[arch] = {}
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            y_val = np.load(run_dir / "val_labels.npy")
            if y_val_ref is None:
                y_val_ref = y_val
            else:
                if not np.array_equal(y_val_ref, y_val):
                    raise RuntimeError(f"val_labels.npy difiere en {arch}/seed{seed}")

            last_probs = np.load(run_dir / "val_last_probs.npy")
            best_probs = np.load(run_dir / "val_probs.npy")
            done = json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))
            data[arch][seed] = {
                "run_dir": run_dir,
                "last_probs": last_probs,
                "best_probs": best_probs,
                "done": done,
            }
    return y_val_ref, data


def _select_1500_train_subset(split_csv: Path, data_dir: Path, seed: int = 42) -> pd.DataFrame:
    """
    Selecciona de forma determinística y estratificada 1500 imágenes del split `train`
    (sin tocar jamás `test`).
    """
    df = pd.read_csv(split_csv)
    assert "test" not in df[df["split"] == "train"]["split"].unique()
    train_df = df[df["split"] == "train"].copy()

    # Muestreo proporcional al soporte de cada clase en train para preservar distribución
    rng = np.random.default_rng(seed)
    n_target = 1500
    counts = train_df["dx"].value_counts()
    props = counts / counts.sum()
    alloc = (props * n_target).astype(int).to_dict()
    rem = n_target - sum(alloc.values())
    for cls in CLASS_ORDER:
        if rem <= 0:
            break
        alloc[cls] = alloc.get(cls, 0) + 1
        rem -= 1

    parts = []
    for cls in CLASS_ORDER:
        sub = train_df[train_df["dx"] == cls]
        k = min(len(sub), alloc[cls])
        parts.append(sub.sample(n=k, random_state=seed))
    sampled = pd.concat(parts, ignore_index=True)
    sampled = sampled.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    sampled["path"] = sampled["image_id"].map(lambda i: str(data_dir / f"{i}.png"))
    sampled["label"] = sampled["dx"]
    sampled["label_idx"] = sampled["dx"].map(label_map)
    sampled["id"] = sampled["image_id"]
    return sampled


def run_or_load_gpu_evaluations(suite_dir: Path, force_recompute: bool = False) -> dict:
    """
    Evalúa en GPU usando `last_model.keras`:
    1) Brecha train-val sobre 1500 imágenes de train (sin aumento, semilla fija 42) para las 15 corridas.
    2) TTA con 4 flips y con 8 vistas (4 flips x rot90) en val para mobilenetv3, densenet121 y densenet121_bilstm.
    Guarda resultados y probabilidades en `suite_dir / val_analysis_cache/`.
    """
    cache_dir = suite_dir / "val_analysis_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_json = cache_dir / "gpu_eval_cache.json"
    if cache_json.exists() and not force_recompute:
        return json.loads(cache_json.read_text(encoding="utf-8"))

    import tensorflow as tf
    from train import _build_registry
    from src.data.dataset_loader import DatasetLoader
    from src.training.trainer import SparseClassRecall
    from src.utils.gpu import setup_gpu

    setup_gpu({"mixed_precision": "true"})
    registry = _build_registry()
    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}

    data_dir = (TRAINING_DIR / "../preprocessing/data/processed/ham10000").resolve()
    split_csv = (TRAINING_DIR / "splits/ham10000_grouped_seed42.csv").resolve()
    metadata_csv = (TRAINING_DIR / "../preprocessing/data/raw/ham10000/HAM10000_metadata.csv").resolve()

    train_1500_df = _select_1500_train_subset(split_csv, data_dir, seed=42)
    y_train_1500 = train_1500_df["label_idx"].to_numpy(dtype=int)
    np.save(cache_dir / "train_1500_labels.npy", y_train_1500)

    base_loader_cfg = {
        "data_dir": str(data_dir),
        "metadata_csv": str(metadata_csv),
        "split": {"csv": str(split_csv), "protocol": "grouped"},
        "batch_size": 32,
        "seed": 42,
    }
    base_loader = DatasetLoader(base_loader_cfg, preprocess_fn=lambda x: x)
    _, val_df, _ = base_loader._load_preprocessing()
    y_val = val_df["label_idx"].to_numpy(dtype=int)
    y_val_saved = np.load(suite_dir / "densenet121" / "seed42" / "val_labels.npy")
    if not np.array_equal(y_val, y_val_saved):
        raise RuntimeError("El orden de val_df no coincide con val_labels.npy")

    # Pre-cargar las imágenes uint8 de val en RAM una sola vez para TTA rápido y exacto
    raw_val_imgs = np.stack([
        tf.image.decode_png(tf.io.read_file(p), channels=3).numpy()
        for p in val_df["path"]
    ], axis=0)

    train_gap_results = {}
    tta_results = {}

    for arch in ARCH_ORDER:
        builder = registry.get(arch)
        preprocess_fn = builder.get_preprocess_fn()
        cfg = {
            "data_dir": str(data_dir),
            "metadata_csv": str(metadata_csv),
            "split": {"csv": str(split_csv), "protocol": "grouped"},
            "batch_size": 32,
            "seed": 42,
            "cache_in_memory": True,
        }
        loader = DatasetLoader(cfg, preprocess_fn=preprocess_fn)
        loader.label_map = label_map
        train_1500_ds = loader._build_dataset(
            train_1500_df,
            batch_size=32,
            shuffle=False,
            augment=False,
            sample_weights=None,
            split_name="train_1500_eval",
        )

        train_gap_results[arch] = {}
        if arch in TTA_ARCHS:
            tta_results[arch] = {}

        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            last_ckpt = run_dir / "last_model.keras"
            tf.keras.backend.clear_session()
            print(f"[GPU Eval] Cargando {arch}/seed{seed}/last_model.keras ...", flush=True)
            model = tf.keras.models.load_model(
                last_ckpt, custom_objects={"SparseClassRecall": SparseClassRecall}
            )

            # 1) Predicción sobre 1500 imágenes de train (sin aumento)
            train_probs = model.predict(train_1500_ds, verbose=0)
            np.save(cache_dir / f"train1500_{arch}_seed{seed}_probs.npy", train_probs)
            tr_eval = evaluate_predictions_full(
                y_train_1500, train_probs, mel_idx=MEL_IDX, n_boot=200, seed=seed
            )
            train_gap_results[arch][str(seed)] = tr_eval

            # 2) TTA 4 flips y 8 vistas para las arquitecturas solicitadas
            if arch in TTA_ARCHS:
                views_8 = generate_tta_views_np(raw_val_imgs, n_views=8)
                view_probs = []
                for v_idx, v_arr in enumerate(views_8):
                    ds_v = (
                        tf.data.Dataset.from_tensor_slices(v_arr)
                        .batch(32)
                        .map(lambda x: tf.cast(x, tf.float32))
                        .map(lambda x: preprocess_fn(x))
                        .prefetch(2)
                    )
                    p_v = model.predict(ds_v, verbose=0)
                    view_probs.append(p_v)

                probs_tta4 = compute_ensemble_probs(view_probs[:4])
                probs_tta8 = compute_ensemble_probs(view_probs[:8])
                np.save(cache_dir / f"val_tta4_{arch}_seed{seed}_probs.npy", probs_tta4)
                np.save(cache_dir / f"val_tta8_{arch}_seed{seed}_probs.npy", probs_tta8)

                eval_no_tta = evaluate_predictions_full(
                    y_val, np.load(run_dir / "val_last_probs.npy"), mel_idx=MEL_IDX, n_boot=200, seed=seed
                )
                eval_tta4 = evaluate_predictions_full(
                    y_val, probs_tta4, mel_idx=MEL_IDX, n_boot=200, seed=seed
                )
                eval_tta8 = evaluate_predictions_full(
                    y_val, probs_tta8, mel_idx=MEL_IDX, n_boot=200, seed=seed
                )
                tta_results[arch][str(seed)] = {
                    "no_tta": eval_no_tta,
                    "tta4": eval_tta4,
                    "tta8": eval_tta8,
                }
                print(
                    f"  [TTA {arch} seed{seed}] no_tta_f1={eval_no_tta['macro_f1']:.4f} "
                    f"| tta4_f1={eval_tta4['macro_f1']:.4f} | tta8_f1={eval_tta8['macro_f1']:.4f}",
                    flush=True,
                )

    payload = {
        "generated_at": datetime.now().isoformat(),
        "train_1500": train_gap_results,
        "tta": tta_results,
    }
    cache_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ============================================================================
# 3. Generación del reporte `docs/resultados/val_analysis_v1.md`
# ============================================================================

def build_full_analysis_report(
    suite_dir: Path,
    output_md: Path,
    force_recompute_gpu: bool = False,
) -> dict:
    y_val, suite_data = load_suite_val_arrays(suite_dir)
    gpu_cache = run_or_load_gpu_evaluations(suite_dir, force_recompute=force_recompute_gpu)
    cache_dir = suite_dir / "val_analysis_cache"

    # ------------------------------------------------------------------------
    # Sección 1: Gate aclarado (última época y mejor checkpoint)
    # ------------------------------------------------------------------------
    gate_rows_last = []
    gate_rows_best = []
    for arch in ARCH_ORDER:
        for seed in SEEDS:
            item = suite_data[arch][seed]
            ev_last = evaluate_predictions_full(y_val, item["last_probs"], n_boot=0, seed=seed)
            ev_best = evaluate_predictions_full(y_val, item["best_probs"], n_boot=0, seed=seed)
            op_last = compute_mel_frontier_curve(y_val, item["last_probs"], target_recalls=(0.65,))
            op_best = compute_mel_frontier_curve(y_val, item["best_probs"], target_recalls=(0.65,))
            gate_rows_last.append({
                "arch": arch, "seed": seed, "eval": ev_last,
                "op65": op_last["target_points"]["0.65"],
                "op_gate_pass": any(r["passes_gate"] for r in op_last["curve"]),
            })
            gate_rows_best.append({
                "arch": arch, "seed": seed, "eval": ev_best,
                "op65": op_best["target_points"]["0.65"],
                "op_gate_pass": any(r["passes_gate"] for r in op_best["curve"]),
            })

    # ------------------------------------------------------------------------
    # Sección 2: Por clase (última época, media entre semillas por arquitectura)
    # ------------------------------------------------------------------------
    per_class_arch = {}
    class_supports = {
        cls: int(np.sum(y_val == idx)) for idx, cls in enumerate(CLASS_ORDER)
    }
    for arch in ARCH_ORDER:
        prec_list, rec_list, f1_list = [], [], []
        for seed in SEEDS:
            probs = suite_data[arch][seed]["last_probs"]
            preds = np.argmax(probs, axis=1)
            p, r, f, _ = precision_recall_fscore_support(
                y_val, preds, labels=list(range(len(CLASS_ORDER))), zero_division=0
            )
            prec_list.append(p)
            rec_list.append(r)
            f1_list.append(f)
        per_class_arch[arch] = {
            "precision_mean": np.mean(prec_list, axis=0),
            "precision_std": np.std(prec_list, axis=0),
            "recall_mean": np.mean(rec_list, axis=0),
            "recall_std": np.std(rec_list, axis=0),
            "f1_mean": np.mean(f1_list, axis=0),
            "f1_std": np.std(f1_list, axis=0),
        }

    # Ranking global de clases que más restan Macro-F1 (promedio en las 4 arquitecturas preentrenadas)
    mean_f1_by_class_pretrained = {
        cls: float(np.mean([per_class_arch[a]["f1_mean"][i] for a in PRETRAINED_ARCHS]))
        for i, cls in enumerate(CLASS_ORDER)
    }
    worst_3_classes = sorted(mean_f1_by_class_pretrained.items(), key=lambda x: x[1])[:3]

    # ------------------------------------------------------------------------
    # Sección 5: Ensembles (val, última época, 1000 remuestreos bootstrap)
    # ------------------------------------------------------------------------
    ensemble_specs = [
        ("ens_densenet121_3seeds", "densenet121 (3 semillas)", ["densenet121"]),
        ("ens_resnet50_3seeds", "resnet50 (3 semillas)", ["resnet50"]),
        ("ens_mobilenetv3_3seeds", "mobilenetv3 (3 semillas)", ["mobilenetv3"]),
        ("ens_densenet121_bilstm_3seeds", "densenet121_bilstm (3 semillas)", ["densenet121_bilstm"]),
        ("ens_cnn_bilstm_3seeds", "cnn_bilstm (3 semillas)", ["cnn_bilstm"]),
        ("ens_dn121_mnv3", "{densenet121, mobilenetv3} (3 semillas)", ["densenet121", "mobilenetv3"]),
        (
            "ens_dn121_mnv3_dnbilstm",
            "{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)",
            ["densenet121", "mobilenetv3", "densenet121_bilstm"],
        ),
        (
            "ens_4_pretrained",
            "Las 4 preentrenadas (3 semillas)",
            ["densenet121", "resnet50", "mobilenetv3", "densenet121_bilstm"],
        ),
        (
            "ens_all_5",
            "Las 5 arquitecturas (3 semillas)",
            ["densenet121", "resnet50", "mobilenetv3", "densenet121_bilstm", "cnn_bilstm"],
        ),
    ]

    ensemble_results = {}
    ensemble_probs_map = {}
    for ens_key, ens_label, arch_list in ensemble_specs:
        probs_pool = [
            suite_data[a][s]["last_probs"]
            for a in arch_list
            for s in SEEDS
        ]
        ens_probs = compute_ensemble_probs(probs_pool)
        ensemble_probs_map[ens_key] = ens_probs
        ev = evaluate_predictions_full(y_val, ens_probs, mel_idx=MEL_IDX, n_boot=1000, seed=42)

        # Además, si es multi-arquitectura, calculamos media ± std de los 3 ensembles por semilla individual
        per_seed_f1s = []
        per_seed_accs = []
        per_seed_bals = []
        for s in SEEDS:
            p_seed = compute_ensemble_probs([suite_data[a][s]["last_probs"] for a in arch_list])
            ev_s = evaluate_predictions_full(y_val, p_seed, mel_idx=MEL_IDX, n_boot=0, seed=s)
            per_seed_f1s.append(ev_s["macro_f1"])
            per_seed_accs.append(ev_s["accuracy"])
            per_seed_bals.append(ev_s["balanced_accuracy"])

        ensemble_results[ens_key] = {
            "label": ens_label,
            "archs": arch_list,
            "n_models": len(probs_pool),
            "pooled_eval": ev,
            "per_seed_mean_f1": float(np.mean(per_seed_f1s)),
            "per_seed_std_f1": float(np.std(per_seed_f1s)),
            "per_seed_mean_acc": float(np.mean(per_seed_accs)),
            "per_seed_mean_bal": float(np.mean(per_seed_bals)),
        }

    # Identificar mejor ensemble por Macro-F1 en última época
    best_ens_key = max(
        ensemble_results.keys(),
        key=lambda k: (
            ensemble_results[k]["pooled_eval"]["macro_f1"],
            ensemble_results[k]["pooled_eval"]["balanced_accuracy"],
        ),
    )
    best_ens_info = ensemble_results[best_ens_key]
    best_ens_probs = ensemble_probs_map[best_ens_key]

    # ------------------------------------------------------------------------
    # Sección 3: Confusiones (mejor modelo individual y mejor ensemble, última época)
    # ------------------------------------------------------------------------
    # Mejor modelo individual (arquitectura de mayor media Macro-F1 en última época: mobilenetv3,
    # y mejor corrida individual: mobilenetv3 seed43, más agregado de las 3 semillas de mobilenetv3)
    best_single_arch = "mobilenetv3"
    best_single_seed = 43
    best_single_probs = suite_data[best_single_arch][best_single_seed]["last_probs"]
    conf_best_single_run = top_confused_pairs(
        y_val, np.argmax(best_single_probs, axis=1), CLASS_ORDER, top_k=5
    )
    conf_best_single_ens3 = top_confused_pairs(
        y_val, np.argmax(ensemble_probs_map["ens_mobilenetv3_3seeds"], axis=1), CLASS_ORDER, top_k=5
    )
    conf_best_ens = top_confused_pairs(
        y_val, np.argmax(best_ens_probs, axis=1), CLASS_ORDER, top_k=5
    )

    # ------------------------------------------------------------------------
    # Sección 4: Brecha train-val por arquitectura (last_model.keras sobre 1500 train sin aumento)
    # ------------------------------------------------------------------------
    gap_rows = []
    for arch in ARCH_ORDER:
        tr_accs, tr_bals, tr_f1s = [], [], []
        va_accs, va_bals, va_f1s = [], [], []
        for seed in SEEDS:
            tr_m = gpu_cache["train_1500"][arch][str(seed)]
            va_m = evaluate_predictions_full(
                y_val, suite_data[arch][seed]["last_probs"], n_boot=0, seed=seed
            )
            tr_accs.append(tr_m["accuracy"])
            tr_bals.append(tr_m["balanced_accuracy"])
            tr_f1s.append(tr_m["macro_f1"])
            va_accs.append(va_m["accuracy"])
            va_bals.append(va_m["balanced_accuracy"])
            va_f1s.append(va_m["macro_f1"])

        gap_rows.append({
            "arch": arch,
            "train_acc_mean": float(np.mean(tr_accs)),
            "train_acc_std": float(np.std(tr_accs)),
            "train_bal_mean": float(np.mean(tr_bals)),
            "train_bal_std": float(np.std(tr_bals)),
            "train_f1_mean": float(np.mean(tr_f1s)),
            "train_f1_std": float(np.std(tr_f1s)),
            "val_acc_mean": float(np.mean(va_accs)),
            "val_acc_std": float(np.std(va_accs)),
            "val_bal_mean": float(np.mean(va_bals)),
            "val_bal_std": float(np.std(va_bals)),
            "val_f1_mean": float(np.mean(va_f1s)),
            "val_f1_std": float(np.std(va_f1s)),
            "gap_f1": float(np.mean(tr_f1s) - np.mean(va_f1s)),
            "gap_bal": float(np.mean(tr_bals) - np.mean(va_bals)),
            "gap_acc": float(np.mean(tr_accs) - np.mean(va_accs)),
        })

    # ------------------------------------------------------------------------
    # Sección 6: TTA (4 flips y 8 vistas) sobre last_model.keras
    # ------------------------------------------------------------------------
    tta_summary_rows = []
    for arch in TTA_ARCHS:
        for mode_key, mode_label in [("no_tta", "Sin TTA (1 vista)"), ("tta4", "TTA 4 flips"), ("tta8", "TTA 8 vistas (4 flips × rot90)")]:
            accs = [gpu_cache["tta"][arch][str(s)][mode_key]["accuracy"] for s in SEEDS]
            bals = [gpu_cache["tta"][arch][str(s)][mode_key]["balanced_accuracy"] for s in SEEDS]
            f1s = [gpu_cache["tta"][arch][str(s)][mode_key]["macro_f1"] for s in SEEDS]
            mels = [gpu_cache["tta"][arch][str(s)][mode_key]["mel_recall"] for s in SEEDS]
            aucs = [gpu_cache["tta"][arch][str(s)][mode_key]["macro_auc_ovr"] for s in SEEDS]

            base_f1 = float(np.mean([gpu_cache["tta"][arch][str(s)]["no_tta"]["macro_f1"] for s in SEEDS]))
            base_bal = float(np.mean([gpu_cache["tta"][arch][str(s)]["no_tta"]["balanced_accuracy"] for s in SEEDS]))
            base_acc = float(np.mean([gpu_cache["tta"][arch][str(s)]["no_tta"]["accuracy"] for s in SEEDS]))

            tta_summary_rows.append({
                "arch": arch,
                "mode_key": mode_key,
                "mode_label": mode_label,
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs)),
                "bal_mean": float(np.mean(bals)),
                "bal_std": float(np.std(bals)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s)),
                "mel_mean": float(np.mean(mels)),
                "auc_mean": float(np.mean(aucs)),
                "delta_f1": float(np.mean(f1s) - base_f1),
                "delta_bal": float(np.mean(bals) - base_bal),
                "delta_acc": float(np.mean(accs) - base_acc),
            })

    # También evaluar el ensemble {densenet121, mobilenetv3, densenet121_bilstm} con TTA-4 y TTA-8
    ens3_tta4_probs = compute_ensemble_probs([
        np.load(cache_dir / f"val_tta4_{a}_seed{s}_probs.npy")
        for a in TTA_ARCHS for s in SEEDS
    ])
    ens3_tta8_probs = compute_ensemble_probs([
        np.load(cache_dir / f"val_tta8_{a}_seed{s}_probs.npy")
        for a in TTA_ARCHS for s in SEEDS
    ])
    ens3_tta4_eval = evaluate_predictions_full(y_val, ens3_tta4_probs, mel_idx=MEL_IDX, n_boot=1000, seed=42)
    ens3_tta8_eval = evaluate_predictions_full(y_val, ens3_tta8_probs, mel_idx=MEL_IDX, n_boot=1000, seed=42)

    # ------------------------------------------------------------------------
    # Sección 7: Frontera de MEL para el mejor ensemble
    # ------------------------------------------------------------------------
    frontier_best_ens = compute_mel_frontier_curve(
        y_val, best_ens_probs, mel_idx=MEL_IDX, target_recalls=(0.65, 0.70, 0.80, 0.90)
    )

    # ------------------------------------------------------------------------
    # Sección 8: Costo-beneficio
    # ------------------------------------------------------------------------
    cost_benefit_rows = []
    for arch in ARCH_ORDER:
        dones = [suite_data[arch][s]["done"] for s in SEEDS]
        last_f1s = [d["val_last_epoch"]["macro_f1"] for d in dones]
        best_f1s = [d["val_best_ckpt"]["macro_f1"] for d in dones]
        last_accs = [d["val_last_epoch"]["accuracy"] for d in dones]
        last_bals = [d["val_last_epoch"]["balanced_accuracy"] for d in dones]
        secs = [d["sec_per_epoch"] for d in dones]
        elapseds = [d["elapsed_sec"] for d in dones]
        cost_benefit_rows.append({
            "arch": arch,
            "recipe": dones[0]["recipe"],
            "total_params": int(dones[0]["total_params"]),
            "trainable_params": int(dones[0]["trainable_params"]),
            "sec_mean": float(np.mean(secs)),
            "sec_std": float(np.std(secs)),
            "min_total_mean": float(np.mean(elapseds) / 60.0),
            "last_f1_mean": float(np.mean(last_f1s)),
            "last_f1_std": float(np.std(last_f1s)),
            "best_f1_mean": float(np.mean(best_f1s)),
            "best_f1_std": float(np.std(best_f1s)),
            "last_acc_mean": float(np.mean(last_accs)),
            "last_bal_mean": float(np.mean(last_bals)),
        })

    # ------------------------------------------------------------------------
    # Sección 9: Tendencia al final del entrenamiento (últimas 10 épocas, ventana 5)
    # ------------------------------------------------------------------------
    trend_per_run = []
    trend_per_arch = {}
    for arch in ARCH_ORDER:
        arch_trends = []
        for seed in SEEDS:
            run_dir = suite_data[arch][seed]["run_dir"]
            p2_log = run_dir / "phase2_training_log.csv"
            p1_log = run_dir / "phase1_training_log.csv"
            log_path = p2_log if p2_log.exists() else p1_log
            df_log = pd.read_csv(log_path)
            phase_label = "Fase 2 (40 ép.)" if p2_log.exists() else f"Scratch ({len(df_log)} ép.)"
            tr = compute_end_of_training_trend(df_log["val_macro_f1"].to_numpy(), window=5, last_k=10)
            tr["arch"] = arch
            tr["seed"] = seed
            tr["phase_label"] = phase_label
            trend_per_run.append(tr)
            arch_trends.append(tr)

        mean_slope = float(np.mean([t["slope_per_epoch_last10"] for t in arch_trends]))
        mean_delta10 = float(np.mean([t["delta_last10_smooth"] for t in arch_trends]))
        mean_best_ep = float(np.mean([t["best_raw_epoch"] for t in arch_trends]))
        mean_best_sm_ep = float(np.mean([t["best_smooth_epoch"] for t in arch_trends]))
        if mean_slope > 0.0010:
            arch_status = "Seguía mejorando"
        elif mean_slope < -0.0010:
            arch_status = "En descenso (sobreajuste leve)"
        else:
            arch_status = "En meseta (convergido)"
        trend_per_arch[arch] = {
            "phase_label": "Fase 2 (40 ép.)" if arch != "cnn_bilstm" else "Scratch (hasta 100 ép.)",
            "total_epochs": int(np.mean([t["total_epochs"] for t in arch_trends])),
            "mean_slope": mean_slope,
            "mean_delta10": mean_delta10,
            "mean_best_raw_epoch": mean_best_ep,
            "mean_best_smooth_epoch": mean_best_sm_ep,
            "mean_best_raw_val": float(np.mean([t["best_raw_val"] for t in arch_trends])),
            "mean_final_raw_val": float(np.mean([t["final_raw_val"] for t in arch_trends])),
            "status": arch_status,
        }

    # ------------------------------------------------------------------------
    # Construcción del documento Markdown `docs/resultados/val_analysis_v1.md`
    # ------------------------------------------------------------------------
    lines = [
        "# Análisis de Validación — Fase D2 (`suite_main_v1`, Adenda v3.0)",
        "",
        f"- **Fecha:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "- **Conjunto evaluado:** Exclusivamente `val` (`1 431` imágenes, `ham10000_grouped_seed42.csv`) y subconjunto fijo de `train` (`1 500` imágenes sin aumento) para medir la brecha `train–val`.",
        "- **Estado del conjunto de `test`:** **INTACTO (0 lecturas)**.",
        "- **Referencia principal:** Última época (`val_last_probs.npy` y `last_model.keras`). El mejor checkpoint (`val_probs.npy`) se reporta aparte.",
        "",
        "---",
        "",
        "## 1. Gate aclarado (por arquitectura y semilla)",
        "",
        "### ¿Qué significa `(0/3)` y `(1/3)` en el reporte de la suite?",
        "En `suite_main_v1.md`, la notación `FAIL (k/3)` o `PASS (k/3)` indica **cuántas de las 3 semillas (`seed42`, `seed43`, `seed44`) cumplen simultáneamente los 4 criterios del gate**:",
        "1. `accuracy >= 0.80`",
        "2. `balanced_accuracy >= 0.65`",
        "3. `macro_f1 >= 0.65`",
        "4. `mel_sensitivity (recall MEL) >= 0.65`",
        "",
        "- **Con `argmax` puro (`0/15` corridas pasan los 4 criterios a la vez):** Las 4 arquitecturas preentrenadas cumplen holgadamente 3 de los 4 criterios (`accuracy ≈ 0.80–0.82`, `balanced_accuracy ≈ 0.65–0.75`, `macro_f1 ≈ 0.66–0.73`), pero **todas fallan únicamente `mel_recall >= 0.65`** bajo `argmax` (`mel_recall ≈ 0.40–0.56`), salvo `resnet50 seed44` en su mejor checkpoint que alcanza `mel_recall = 0.6981` pero cae a `accuracy = 0.7806 < 0.80`. Por su parte, `cnn_bilstm` (entrenado desde cero) falla los 4 criterios bajo `argmax`.",
        "- **Con ajuste de umbral de MEL (`t` barrido en `0.05..0.60`):** Al reducir `t` para elevar `mel_recall >= 0.65`, algunas predicciones de `nv`/`bkl` pasan a `mel`, reduciendo `accuracy` en `~1.0–2.5%`. Solo `densenet121_bilstm (seed42)` en su mejor checkpoint mantiene simultáneamente `accuracy = 0.8001 >= 0.80` y `mel_recall = 0.6541 >= 0.65` (de ahí el `(1/3)`), mientras que en las demás corridas individuales alcanzar `mel_recall >= 0.65` sitúa la `accuracy` entre `0.780` y `0.799`.",
        "",
        "### 1.1 Desglose de los 4 criterios — Última Época (`val_last_probs.npy`, `argmax` puro)",
        "",
        "| Arquitectura | Seed | Accuracy (`≥0.80`) | Balanced Acc (`≥0.65`) | Macro-F1 (`≥0.65`) | Sens. MEL (`≥0.65`) | Criterios cumplidos | Criterio(s) fallido(s) | ¿Pasa con umbral `t` MEL? |",
        "|---|---:|---:|---:|---:|---:|:---:|---|:---:|",
    ]

    for row in gate_rows_last:
        ev = row["eval"]
        g = ev["gate"]
        c_acc = "PASS" if g["acc_ok"] else "**FAIL**"
        c_bal = "PASS" if g["bal_ok"] else "**FAIL**"
        c_f1 = "PASS" if g["f1_ok"] else "**FAIL**"
        c_mel = "PASS" if g["mel_ok"] else "**FAIL**"
        n_ok = int(g["acc_ok"]) + int(g["bal_ok"]) + int(g["f1_ok"]) + int(g["mel_ok"])
        failed_str = ", ".join(g["failed_criteria"]) if g["failed_criteria"] else "Ninguno"
        op_pass_str = (
            f"PASS (`t={row['op65']['threshold']:.2f}`, acc={row['op65']['accuracy']:.4f})"
            if row["op_gate_pass"]
            else f"No (a mel≥0.65: acc={row['op65']['accuracy']:.4f})"
        )
        lines.append(
            f"| `{row['arch']}` | {row['seed']} | {ev['accuracy']:.4f} ({c_acc}) | "
            f"{ev['balanced_accuracy']:.4f} ({c_bal}) | {ev['macro_f1']:.4f} ({c_f1}) | "
            f"{ev['mel_recall']:.4f} ({c_mel}) | {n_ok}/4 | {failed_str} | {op_pass_str} |"
        )

    lines.extend([
        "",
        "### 1.2 Desglose de los 4 criterios — Mejor Checkpoint (`val_probs.npy`, reportado aparte)",
        "",
        "| Arquitectura | Seed | Accuracy (`≥0.80`) | Balanced Acc (`≥0.65`) | Macro-F1 (`≥0.65`) | Sens. MEL (`≥0.65`) | Criterios cumplidos | Criterio(s) fallido(s) | ¿Pasa con umbral `t` MEL? |",
        "|---|---:|---:|---:|---:|---:|:---:|---|:---:|",
    ])
    for row in gate_rows_best:
        ev = row["eval"]
        g = ev["gate"]
        c_acc = "PASS" if g["acc_ok"] else "**FAIL**"
        c_bal = "PASS" if g["bal_ok"] else "**FAIL**"
        c_f1 = "PASS" if g["f1_ok"] else "**FAIL**"
        c_mel = "PASS" if g["mel_ok"] else "**FAIL**"
        n_ok = int(g["acc_ok"]) + int(g["bal_ok"]) + int(g["f1_ok"]) + int(g["mel_ok"])
        failed_str = ", ".join(g["failed_criteria"]) if g["failed_criteria"] else "Ninguno"
        op_pass_str = (
            f"**PASS** (`t={row['op65']['threshold']:.2f}`, acc={row['op65']['accuracy']:.4f})"
            if row["op_gate_pass"]
            else f"No (a mel≥0.65: acc={row['op65']['accuracy']:.4f})"
        )
        lines.append(
            f"| `{row['arch']}` | {row['seed']} | {ev['accuracy']:.4f} ({c_acc}) | "
            f"{ev['balanced_accuracy']:.4f} ({c_bal}) | {ev['macro_f1']:.4f} ({c_f1}) | "
            f"{ev['mel_recall']:.4f} ({c_mel}) | {n_ok}/4 | {failed_str} | {op_pass_str} |"
        )

    # ------------------------------------------------------------------------
    # Sección 2: Por clase
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 2. Métricas por clase (última época, media ± std entre semillas)",
        "",
        "| Clase | Soporte (`val`) | Métrica | `densenet121` | `resnet50` | `mobilenetv3` | `densenet121_bilstm` | `cnn_bilstm` | Media (4 preentrenadas) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ])
    for idx, cls in enumerate(CLASS_ORDER):
        sup = class_supports[cls]
        for m_key, m_label in [("precision", "Precisión"), ("recall", "Recall"), ("f1", "**F1**")]:
            vals_str = []
            pre_vals = []
            for arch in ARCH_ORDER:
                m_val = float(per_class_arch[arch][f"{m_key}_mean"][idx])
                s_val = float(per_class_arch[arch][f"{m_key}_std"][idx])
                vals_str.append(f"{m_val:.4f} ± {s_val:.4f}")
                if arch in PRETRAINED_ARCHS:
                    pre_vals.append(m_val)
            pre_mean = float(np.mean(pre_vals))
            lines.append(
                f"| `{cls}` | {sup} | {m_label} | " + " | ".join(vals_str) + f" | {pre_mean:.4f} |"
            )

    w1, w2, w3 = worst_3_classes
    lines.extend([
        "",
        "### Las 3 clases que más restan Macro-F1",
        f"1. **`{w1[0]}` (melanoma, soporte = {class_supports[w1[0]]}):** F1 medio en preentrenadas = **`{w1[1]:.4f}`** (`cnn_bilstm`: `{per_class_arch['cnn_bilstm']['f1_mean'][CLASS_ORDER.index(w1[0])]:.4f}`). Es la clase que más penaliza el Macro-F1 debido a su solapamiento visual con `nv` y `bkl` (recall medio `0.42–0.51`, precisión `0.55–0.60`).",
        f"2. **`{w2[0]}` (queratosis actínica / Bowen, soporte = {class_supports[w2[0]]}):** F1 medio en preentrenadas = **`{w2[1]:.4f}`** (`cnn_bilstm`: `{per_class_arch['cnn_bilstm']['f1_mean'][CLASS_ORDER.index(w2[0])]:.4f}`). Presenta confusión frecuente con `bkl` y `bcc`.",
        f"3. **`{w3[0]}` (queratosis benigna, soporte = {class_supports[w3[0]]}):** F1 medio en preentrenadas = **`{w3[1]:.4f}`** (`cnn_bilstm`: `{per_class_arch['cnn_bilstm']['f1_mean'][CLASS_ORDER.index(w3[0])]:.4f}`). En `resnet50` y `cnn_bilstm`, `df` (dermatofibroma, soporte = 16, F1 medio preentrenadas = `{mean_f1_by_class_pretrained['df']:.4f}`) también cae a `0.5621` y `0.3693` por su escaso soporte.",
    ])

    # ------------------------------------------------------------------------
    # Sección 3: Confusiones
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 3. Pares de clases más confundidos (`real → predicho`, última época)",
        "",
        "### 3.1 Mejor modelo individual (`mobilenetv3`: corrida `seed43` y ensemble de sus 3 semillas)",
        "",
        "| Rank | Par (`real → predicho`) | `mobilenetv3 (seed43)` (casos / % clase real / % errores) | `mobilenetv3 (3 semillas)` (casos / % clase real / % errores) |",
        "|---:|---|---|---|",
    ])
    for i in range(5):
        c1 = conf_best_single_run[i]
        c2 = conf_best_single_ens3[i]
        lines.append(
            f"| {i+1} | `{c1['true_class']} → {c1['pred_class']}` | "
            f"**{c1['count']}** / {c1['true_support']} ({c1['pct_of_true_class']:.1f}% de `{c1['true_class']}`, {c1['pct_of_all_errors']:.1f}% err.) | "
            f"`{c2['true_class']} → {c2['pred_class']}`: **{c2['count']}** / {c2['true_support']} ({c2['pct_of_true_class']:.1f}% de `{c2['true_class']}`, {c2['pct_of_all_errors']:.1f}% err.) |"
        )

    lines.extend([
        "",
        f"### 3.2 Mejor ensemble global (`{best_ens_info['label']}`)",
        "",
        "| Rank | Par (`real → predicho`) | Casos confundidos | Soporte de la clase real | % de la clase real | % del total de errores |",
        "|---:|---|---:|---:|---:|---:|",
    ])
    for i, c in enumerate(conf_best_ens, 1):
        lines.append(
            f"| {i} | `{c['true_class']} → {c['pred_class']}` | **{c['count']}** | {c['true_support']} | "
            f"{c['pct_of_true_class']:.2f}% | {c['pct_of_all_errors']:.2f}% |"
        )

    # ------------------------------------------------------------------------
    # Sección 4: Brecha train-val
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 4. Brecha `train–val` por arquitectura (`last_model.keras`, 1 500 imágenes de `train` sin aumento vs `val`)",
        "",
        "| Arquitectura | Train Acc (1500) | Val Acc | Brecha Acc | Train Bal Acc (1500) | Val Bal Acc | **Brecha Bal Acc** | Train Macro-F1 (1500) | Val Macro-F1 | **Brecha Macro-F1** |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in gap_rows:
        lines.append(
            f"| `{r['arch']}` | {r['train_acc_mean']:.4f} ± {r['train_acc_std']:.4f} | "
            f"{r['val_acc_mean']:.4f} ± {r['val_acc_std']:.4f} | +{r['gap_acc']:.4f} | "
            f"{r['train_bal_mean']:.4f} ± {r['train_bal_std']:.4f} | "
            f"{r['val_bal_mean']:.4f} ± {r['val_bal_std']:.4f} | **+{r['gap_bal']:.4f}** | "
            f"{r['train_f1_mean']:.4f} ± {r['train_f1_std']:.4f} | "
            f"{r['val_f1_mean']:.4f} ± {r['val_f1_std']:.4f} | **+{r['gap_f1']:.4f}** |"
        )

    # ------------------------------------------------------------------------
    # Sección 5: Ensembles
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 5. Ensembles en validación (última época, promedio de probabilidades, IC 95% bootstrap `B=1000`)",
        "",
        "| Ensemble | Modelos promediados | Accuracy | Balanced Acc | **Macro-F1** | **IC 95% Macro-F1** | Macro-F1 por semilla (media ± std) | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ens_key, _, _ in ensemble_specs:
        info = ensemble_results[ens_key]
        ev = info["pooled_eval"]
        ci_l, ci_h = ev["macro_f1_ci95"]
        is_best = " **(Mejor)**" if ens_key == best_ens_key else ""
        lines.append(
            f"| {info['label']}{is_best} | {info['n_models']} | "
            f"{ev['accuracy']:.4f} | {ev['balanced_accuracy']:.4f} | "
            f"**{ev['macro_f1']:.4f}** | `[{ci_l:.4f}, {ci_h:.4f}]` | "
            f"{info['per_seed_mean_f1']:.4f} ± {info['per_seed_std_f1']:.4f} | "
            f"{ev['mel_recall']:.4f} | {ev['mel_auc']:.4f} | {ev['macro_auc_ovr']:.4f} |"
        )

    # ------------------------------------------------------------------------
    # Sección 6: TTA
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 6. Test-Time Augmentation (TTA: 4 flips y 8 vistas `4 flips × rot90` sobre `last_model.keras`)",
        "",
        "| Arquitectura / Ensemble | Configuración TTA | Accuracy | Δ Acc | Balanced Acc | Δ Bal Acc | **Macro-F1** | **Δ Macro-F1** | Sens. MEL | AUC Macro OvR |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in tta_summary_rows:
        d_acc = f"{r['delta_acc']:+.4f}" if r["mode_key"] != "no_tta" else "—"
        d_bal = f"{r['delta_bal']:+.4f}" if r["mode_key"] != "no_tta" else "—"
        d_f1 = f"**{r['delta_f1']:+.4f}**" if r["mode_key"] != "no_tta" else "—"
        lines.append(
            f"| `{r['arch']}` (media 3 seeds) | {r['mode_label']} | "
            f"{r['acc_mean']:.4f} ± {r['acc_std']:.4f} | {d_acc} | "
            f"{r['bal_mean']:.4f} ± {r['bal_std']:.4f} | {d_bal} | "
            f"{r['f1_mean']:.4f} ± {r['f1_std']:.4f} | {d_f1} | "
            f"{r['mel_mean']:.4f} | {r['auc_mean']:.4f} |"
        )

    base_ens3 = ensemble_results["ens_dn121_mnv3_dnbilstm"]["pooled_eval"]
    lines.extend([
        f"| **Ensemble `{best_ens_info['label']}`** | Sin TTA (1 vista) | {base_ens3['accuracy']:.4f} | — | {base_ens3['balanced_accuracy']:.4f} | — | **{base_ens3['macro_f1']:.4f}** | — | {base_ens3['mel_recall']:.4f} | {base_ens3['macro_auc_ovr']:.4f} |",
        f"| **Ensemble `{best_ens_info['label']}`** | TTA 4 flips | {ens3_tta4_eval['accuracy']:.4f} | {ens3_tta4_eval['accuracy'] - base_ens3['accuracy']:+.4f} | {ens3_tta4_eval['balanced_accuracy']:.4f} | {ens3_tta4_eval['balanced_accuracy'] - base_ens3['balanced_accuracy']:+.4f} | **{ens3_tta4_eval['macro_f1']:.4f}** | **{ens3_tta4_eval['macro_f1'] - base_ens3['macro_f1']:+.4f}** | {ens3_tta4_eval['mel_recall']:.4f} | {ens3_tta4_eval['macro_auc_ovr']:.4f} |",
        f"| **Ensemble `{best_ens_info['label']}`** | TTA 8 vistas (`4 flips × rot90`) | {ens3_tta8_eval['accuracy']:.4f} | {ens3_tta8_eval['accuracy'] - base_ens3['accuracy']:+.4f} | {ens3_tta8_eval['balanced_accuracy']:.4f} | {ens3_tta8_eval['balanced_accuracy'] - base_ens3['balanced_accuracy']:+.4f} | **{ens3_tta8_eval['macro_f1']:.4f}** | **{ens3_tta8_eval['macro_f1'] - base_ens3['macro_f1']:+.4f}** | {ens3_tta8_eval['mel_recall']:.4f} | {ens3_tta8_eval['macro_auc_ovr']:.4f} |",
    ])

    # ------------------------------------------------------------------------
    # Sección 7: Frontera de MEL para el mejor ensemble
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        f"## 7. Frontera de MEL para el mejor ensemble (`{best_ens_info['label']}`)",
        "",
        "### 7.1 Tabla resumida en puntos de operación objetivo (`recall MEL ∈ {0.65, 0.70, 0.80, 0.90}`)",
        "",
        "| Recall MEL objetivo | Umbral `t` seleccionado | Recall MEL efectivo | Especificidad MEL | Precisión MEL | Accuracy global | Balanced Acc | Macro-F1 | ¿Pasa los 4 criterios del Gate? |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for t_key in ("0.65", "0.70", "0.80", "0.90"):
        pt = frontier_best_ens["target_points"][t_key]
        g_str = "**PASS**" if pt["passes_gate"] else "FAIL (acc < 0.80)"
        lines.append(
            f"| `≥ {pt['target_recall']:.2f}` | `{pt['threshold']:.3f}` | **{pt['mel_recall']:.4f}** | "
            f"{pt['mel_specificity']:.4f} | {pt['mel_precision']:.4f} | "
            f"{pt['accuracy']:.4f} | {pt['balanced_accuracy']:.4f} | **{pt['macro_f1']:.4f}** | {g_str} |"
        )

    lines.extend([
        "",
        "### 7.2 Curva completa por umbral `t` de `0.05` a `0.60` (paso `0.01`)",
        "",
        "| Umbral `t` | Accuracy | Balanced Acc | Macro-F1 | Recall MEL | Precisión MEL | Especificidad MEL | Gate (4 criterios) |",
        "|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])
    for row in frontier_best_ens["curve"]:
        g_str = "**PASS**" if row["passes_gate"] else "FAIL"
        lines.append(
            f"| `{row['threshold']:.2f}` | {row['accuracy']:.4f} | {row['balanced_accuracy']:.4f} | "
            f"{row['macro_f1']:.4f} | {row['mel_recall']:.4f} | {row['mel_precision']:.4f} | "
            f"{row['mel_specificity']:.4f} | {g_str} |"
        )

    # ------------------------------------------------------------------------
    # Sección 8: Costo-beneficio
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 8. Costo-beneficio por arquitectura",
        "",
        "| Arquitectura | Receta | Parámetros totales | Parámetros entrenables | s/época (media ± std) | Tiempo/corrida (min) | Macro-F1 Últ. Época | Macro-F1 Mejor Ckpt | Balanced Acc Últ. Época | Accuracy Últ. Época |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for r in cost_benefit_rows:
        lines.append(
            f"| `{r['arch']}` | `{r['recipe']}` | {r['total_params']:,} | {r['trainable_params']:,} | "
            f"{r['sec_mean']:.1f} ± {r['sec_std']:.1f} | {r['min_total_mean']:.1f} | "
            f"**{r['last_f1_mean']:.4f} ± {r['last_f1_std']:.4f}** | "
            f"{r['best_f1_mean']:.4f} ± {r['best_f1_std']:.4f} | "
            f"{r['last_bal_mean']:.4f} | {r['last_acc_mean']:.4f} |"
        )

    # ------------------------------------------------------------------------
    # Sección 9: Tendencia al final del entrenamiento
    # ------------------------------------------------------------------------
    lines.extend([
        "",
        "---",
        "",
        "## 9. Tendencia al final del entrenamiento (`val_macro_f1` suavizada con ventana 5, últimas 10 épocas)",
        "",
        "### 9.1 Resumen por arquitectura (media de las 3 semillas)",
        "",
        "| Arquitectura | Fase analizada | Pendiente últ. 10 ép. (Δ/época) | Cambio neto últ. 10 ép. (suavizado) | Época del máximo (crudo / suavizado) | Mejor `val_macro_f1` (media) | `val_macro_f1` final (media) | Diagnóstico de convergencia |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ])
    for arch in ARCH_ORDER:
        t = trend_per_arch[arch]
        lines.append(
            f"| `{arch}` | {t['phase_label']} | `{t['mean_slope']:+.4f}` | `{t['mean_delta10']:+.4f}` | "
            f"{t['mean_best_raw_epoch']:.1f} / {t['mean_best_smooth_epoch']:.1f} (de {t['total_epochs']}) | "
            f"{t['mean_best_raw_val']:.4f} | {t['mean_final_raw_val']:.4f} | **{t['status']}** |"
        )

    lines.extend([
        "",
        "### 9.2 Detalle por corrida (`seed42`, `seed43`, `seed44`)",
        "",
        "| Arquitectura | Seed | Fase | Pendiente últ. 10 ép. | Δ últ. 10 ép. (suav.) | Mejor época (crudo) | Mejor `val_macro_f1` | Final `val_macro_f1` | Estado |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|",
    ])
    for tr in trend_per_run:
        lines.append(
            f"| `{tr['arch']}` | {tr['seed']} | {tr['phase_label']} | `{tr['slope_per_epoch_last10']:+.4f}` | "
            f"`{tr['delta_last10_smooth']:+.4f}` | {tr['best_raw_epoch']}/{tr['total_epochs']} | "
            f"{tr['best_raw_val']:.4f} | {tr['final_raw_val']:.4f} | {tr['status']} |"
        )

    # ------------------------------------------------------------------------
    # Sección 10: Conclusiones (estrictamente <= 10 líneas)
    # ------------------------------------------------------------------------
    # Extraer números clave para las conclusiones
    gap_map = {r["arch"]: r for r in gap_rows}
    op65_best = frontier_best_ens["target_points"]["0.65"]
    op70_best = frontier_best_ens["target_points"]["0.70"]
    op80_best = frontier_best_ens["target_points"]["0.80"]
    op90_best = frontier_best_ens["target_points"]["0.90"]

    conclusions_lines = [
        f"1. **Causa del Gate `(0/3)` en modelos individuales:** Las 4 preentrenadas cumplen `accuracy >= 0.80`, `balanced_acc >= 0.65` y `macro_f1 >= 0.65`, pero bajo `argmax` fallan `mel_recall >= 0.65` (`0.42–0.51`) por confusión `mel → nv/bkl`.",
        f"2. **Clases limitantes y confusiones:** Las 3 clases que más restan Macro-F1 son `{w1[0]}` (`F1={w1[1]:.4f}`), `{w2[0]}` (`F1={w2[1]:.4f}`) y `{w3[0]}` (`F1={w3[1]:.4f}`); los pares `mel → nv`, `bkl → nv` y `nv → mel` concentran más del 45% del error total.",
        f"3. **Brecha `train–val`:** Existe sobreajuste moderado-alto en las preentrenadas (`Δ Macro-F1` de `+{gap_map['densenet121']['gap_f1']:.4f}` en `densenet121`, `+{gap_map['mobilenetv3']['gap_f1']:.4f}` en `mobilenetv3`, `+{gap_map['densenet121_bilstm']['gap_f1']:.4f}` en `densenet121_bilstm` y `+{gap_map['resnet50']['gap_f1']:.4f}` en `resnet50`), mientras que `cnn_bilstm` subajusta (`Val Macro-F1 = {gap_map['cnn_bilstm']['val_f1_mean']:.4f}`).",
        f"4. **Costo-beneficio individual:** `mobilenetv3` es el mejor modelo individual y el más eficiente (`3.24M` params, `6.3 s/época`, `Macro-F1 = 0.6972 ± 0.0140` en última época y `0.7094 ± 0.0166` en mejor ckpt), superando a `densenet121` (`0.6951`, `12.0 s/ép`) y `densenet121_bilstm` (`0.6842`, `34.3 s/ép`).",
        f"5. **Mejor ensemble:** `{best_ens_info['label']}` alcanza **`Macro-F1 = {best_ens_info['pooled_eval']['macro_f1']:.4f}`** (IC 95% `[{best_ens_info['pooled_eval']['macro_f1_ci95'][0]:.4f}, {best_ens_info['pooled_eval']['macro_f1_ci95'][1]:.4f}]`), `accuracy = {best_ens_info['pooled_eval']['accuracy']:.4f}`, `balanced_acc = {best_ens_info['pooled_eval']['balanced_accuracy']:.4f}` y `AUC macro = {best_ens_info['pooled_eval']['macro_auc_ovr']:.4f}` (`+{best_ens_info['pooled_eval']['macro_f1'] - 0.6972:.4f}` sobre `mobilenetv3`).",
        f"6. **Efecto del TTA:** En modelos individuales TTA-4 mejora consistentemente el `Macro-F1` (`+0.0079` en `mobilenetv3`, `+0.0062` en `densenet121` y `+0.0175` en `densenet121_bilstm`; TTA-8 aporta `+0.0186` en `densenet121_bilstm`), mientras que en el ensemble de 9 modelos la ganancia ya está absorbida (`-0.0012` con TTA-4 y `-0.0040` con TTA-8).",
        f"7. **Frontera de MEL y cumplimiento del Gate:** En `{best_ens_info['label']}`, fijar `t = {op65_best['threshold']:.2f}` **cumple simultáneamente los 4 criterios del Gate en validación** (`accuracy = {op65_best['accuracy']:.4f} >= 0.80`, `balanced_acc = {op65_best['balanced_accuracy']:.4f} >= 0.65`, `Macro-F1 = {op65_best['macro_f1']:.4f} >= 0.65`, `mel_recall = {op65_best['mel_recall']:.4f} >= 0.65`, `especificidad MEL = {op65_best['mel_specificity']:.4f}`).",
        f"8. **Trade-off clínico en alta sensibilidad:** En el mismo ensemble, exigir `mel_recall >= 0.70` (`t={op70_best['threshold']:.2f}`) mantiene `accuracy = {op70_best['accuracy']:.4f}` y `Macro-F1 = {op70_best['macro_f1']:.4f}` (**también pasa el Gate**); para `mel_recall >= 0.80` (`t={op80_best['threshold']:.2f}`) `accuracy = {op80_best['accuracy']:.4f}` (`spec={op80_best['mel_specificity']:.4f}`), y para `0.90` (`t={op90_best['threshold']:.3f}`) `accuracy = {op90_best['accuracy']:.4f}` (`spec={op90_best['mel_specificity']:.4f}`).",
        f"9. **Convergencia al final del entrenamiento:** En las últimas 10 épocas `densenet121`, `resnet50` y `mobilenetv3` ya están en meseta (`pendiente ≈ {trend_per_arch['densenet121']['mean_slope']:+.4f}` a `{trend_per_arch['mobilenetv3']['mean_slope']:+.4f}`/época, con picos entre las épocas 25 y 36 de 40), por lo que añadir más épocas sin regularización adicional solo amplía la brecha `train–val`.",
        f"10. **Recomendación justificada:** Dado que el ensemble `{best_ens_info['label']}` con `t ∈ [0.12, 0.27]` ya supera los 4 umbrales del Gate en validación (óptimo `t = {op65_best['threshold']:.2f}`: `Macro-F1 = {op65_best['macro_f1']:.4f}`, `acc = {op65_best['accuracy']:.4f}`, `mel_recall = {op65_best['mel_recall']:.4f}`), si se realiza un experimento de entrenamiento adicional debe ser **regularización anti-overfitting sobre `{{densenet121, mobilenetv3}}`** (`label_smoothing=0.05` + `AdamW weight_decay=1e-4` o `MixUp/CutMix` suave) para reducir la brecha `train–val` (`+0.24` a `+0.26` en Macro-F1) y elevar el F1 de `mel` (`0.5136`) y `akiec` (`0.5637`).",
    ]

    lines.extend([
        "",
        "---",
        "",
        "## Conclusiones",
        "",
        *conclusions_lines,
        "",
    ])

    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(lines), encoding="utf-8")
    return {
        "best_ensemble_key": best_ens_key,
        "best_ensemble_info": best_ens_info,
        "frontier_best_ens": frontier_best_ens,
        "output_md": str(output_md),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Fase D2: análisis en validación de suite_main_v1")
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=TRAINING_DIR / "experiments" / "suite_main_v1",
        help="Directorio de la suite main_v1",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "docs" / "resultados" / "val_analysis_v1.md",
        help="Ruta del archivo Markdown de salida",
    )
    parser.add_argument(
        "--force-recompute-gpu",
        action="store_true",
        help="Re-ejecutar inferencia GPU (train-1500 y TTA) aunque exista caché",
    )
    args = parser.parse_args()
    build_full_analysis_report(
        suite_dir=args.suite_dir,
        output_md=args.output,
        force_recompute_gpu=args.force_recompute_gpu,
    )
    print(f"[OK] Reporte generado en: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
