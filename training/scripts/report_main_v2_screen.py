"""
Generador del reporte de cribado `docs/resultados/main_v2_screen.md` (Adenda v6.0 §6, solo val).

Incluye:
1. Tabla por modelo (última época y mejor checkpoint): accuracy, balanced acc, Macro-F1,
   Weighted-F1, sens. y AUC de MEL, AUC macro, parámetros, s/época y minutos por corrida.
2. F1 por clase (7 clases: akiec, bcc, bkl, df, mel, nv, vasc) en última época y mejor checkpoint.
3. Brecha train–val sobre las mismas 1,500 imágenes de train sin aumento (`seed=42`, a 384×384).
4. Efecto de la resolución: `densenet121` y `mobilenetv3` a 384 px contra sus corridas `seed42`
   de `suite_main_v1` (224 px), con Δ por métrica.
5. Identificación explícita de los 2 modelos con mayor Macro-F1 de última época.
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from scripts.analyze_val import (
    CLASS_ORDER,
    GATE_THRESHOLDS,
    MEL_IDX,
    _select_1500_train_subset,
    compute_mel_frontier_curve,
    evaluate_predictions_full,
)
from src.data.dataset_loader import DatasetLoader
from src.evaluation.metrics import _specificity_by_class, apply_mel_threshold
from src.training.trainer import SparseClassRecall
from train import _build_registry

SCREEN_ARCHS = ("densenet121", "mobilenetv3", "efficientnetv2s", "convnext_tiny")
RES_COMPARE_ARCHS = ("densenet121", "mobilenetv3")
MEL_TARGET_RECALLS = (0.65, 0.80, 0.90)

MAIN_V1_DIR = TRAINING_DIR / "experiments" / "suite_main_v1"
SCREEN_V2_DIR = TRAINING_DIR / "experiments" / "suite_main_v2_screen"
SPLIT_CSV = (TRAINING_DIR / "splits" / "ham10000_grouped_seed42.csv").resolve()
DATA_DIR_384 = (REPO_ROOT / "preprocessing" / "data" / "processed_384" / "ham10000").resolve()
METADATA_CSV = (REPO_ROOT / "preprocessing" / "data" / "raw" / "ham10000" / "HAM10000_metadata.csv").resolve()
OUT_MD = REPO_ROOT / "docs" / "resultados" / "main_v2_screen.md"


def _get_git_head() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def _compute_mel_targets_exact(y_true: np.ndarray, probs: np.ndarray) -> dict:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score

    frontier = compute_mel_frontier_curve(
        y_true, probs, mel_idx=MEL_IDX, target_recalls=MEL_TARGET_RECALLS
    )
    labels_idx = list(range(len(CLASS_ORDER)))
    mel_probs_pos = np.sort(np.unique(probs[y_true == MEL_IDX, MEL_IDX]))[::-1]

    for target in MEL_TARGET_RECALLS:
        key = f"{target:.2f}"
        pt = frontier["target_points"][key]
        if pt["mel_recall"] >= target:
            continue
        # Si t >= 0.005 no alcanza el recall objetivo (por calibración baja en colas),
        # evaluamos los cuantiles exactos de P(mel) sobre los casos reales de melanoma.
        for t_cand in mel_probs_pos:
            preds = apply_mel_threshold(probs, float(t_cand), mel_idx=MEL_IDX)
            rec = float(recall_score(y_true == MEL_IDX, preds == MEL_IDX, zero_division=0))
            if rec >= target:
                acc = float(accuracy_score(y_true, preds))
                bal = float(balanced_accuracy_score(y_true, preds))
                f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
                prec = float(precision_score(y_true == MEL_IDX, preds == MEL_IDX, zero_division=0))
                cm = confusion_matrix(y_true, preds, labels=labels_idx)
                spec = float(_specificity_by_class(cm)[MEL_IDX])
                gate_ok = (
                    acc >= GATE_THRESHOLDS["accuracy"]
                    and bal >= GATE_THRESHOLDS["balanced_accuracy"]
                    and f1 >= GATE_THRESHOLDS["macro_f1"]
                    and rec >= GATE_THRESHOLDS["mel_recall"]
                )
                frontier["target_points"][key] = {
                    "target_recall": float(target),
                    "source": "exact_empirical_quantile",
                    "threshold": float(t_cand),
                    "accuracy": acc,
                    "balanced_accuracy": bal,
                    "macro_f1": f1,
                    "mel_recall": rec,
                    "mel_precision": prec,
                    "mel_specificity": spec,
                    "passes_gate": bool(gate_ok),
                }
                break
    return frontier


def _eval_with_weighted_f1(y_true: np.ndarray, probs: np.ndarray, with_mel_curve: bool = True) -> dict:
    res = evaluate_predictions_full(y_true, probs, mel_idx=MEL_IDX, n_boot=0, seed=42)
    preds = np.argmax(probs, axis=1)
    labels_idx = list(range(len(CLASS_ORDER)))
    res["weighted_f1"] = float(f1_score(y_true, preds, average="weighted", zero_division=0))
    f1s = f1_score(y_true, preds, average=None, labels=labels_idx, zero_division=0)
    res["per_class"] = {cls: {"f1": float(f1s[i])} for i, cls in enumerate(CLASS_ORDER)}
    cm = confusion_matrix(y_true, preds, labels=labels_idx)
    res["mel_cm_row"] = {cls: int(cm[MEL_IDX, i]) for i, cls in enumerate(CLASS_ORDER)}
    if with_mel_curve:
        res["mel_frontier"] = _compute_mel_targets_exact(y_true, probs)
    return res


def _compute_or_load_train1500_384(arch: str, run_dir: Path, cache_dir: Path) -> dict:
    import tensorflow as tf
    from src.utils.gpu import setup_gpu

    cache_dir.mkdir(parents=True, exist_ok=True)
    probs_cache = cache_dir / f"train1500_384_{arch}_seed42_probs.npy"

    train_sub_df = _select_1500_train_subset(SPLIT_CSV, DATA_DIR_384, seed=42)
    y_train_1500 = train_sub_df["label_idx"].to_numpy(dtype=int)

    if probs_cache.exists():
        probs = np.load(probs_cache)
    else:
        setup_gpu({"mixed_precision": "true"})
        registry = _build_registry()
        builder = registry.get(arch)
        preprocess_fn = builder.get_preprocess_fn()
        label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
        cfg = {
            "data_dir": str(DATA_DIR_384),
            "metadata_csv": str(METADATA_CSV),
            "split": {"csv": str(SPLIT_CSV), "protocol": "grouped"},
            "input_size": 384,
            "input_shape": [384, 384, 3],
            "batch_size": 8,
            "seed": 42,
            "cache_in_memory": True,
        }
        loader = DatasetLoader(cfg, preprocess_fn=preprocess_fn)
        loader.label_map = label_map
        train_1500_ds = loader._build_dataset(
            train_sub_df,
            batch_size=8,
            shuffle=False,
            augment=False,
            sample_weights=None,
            split_name="train_1500_eval_384",
        )
        ckpt_path = run_dir / "last_model.keras"
        tf.keras.backend.clear_session()
        print(f"[Train-1500 384 Eval] Evaluando {arch}/seed42/last_model.keras (batch_size=8) ...", flush=True)
        model = tf.keras.models.load_model(
            ckpt_path,
            custom_objects={"SparseClassRecall": SparseClassRecall},
            compile=False,
        )
        probs = model.predict(train_1500_ds, verbose=0)
        np.save(probs_cache, probs)
        tf.keras.backend.clear_session()

    return _eval_with_weighted_f1(y_train_1500, probs, with_mel_curve=False)


def val_support(y_val: np.ndarray) -> tuple[int, dict[str, int]]:
    """N de val y soporte por clase calculados a partir de las etiquetas (nunca fijados a mano)."""
    y = np.asarray(y_val, dtype=int)
    counts = np.bincount(y, minlength=len(CLASS_ORDER))
    return int(len(y)), {c: int(counts[i]) for i, c in enumerate(CLASS_ORDER)}


def per_class_header(support: dict[str, int]) -> str:
    return (
        "| Modelo | "
        + " | ".join(f"`{c}` (n={support[c]})" for c in CLASS_ORDER)
        + " | **Macro-F1** | **Weighted-F1** |"
    )


def _load_single_run_metrics(suite_dir: Path, arch: str, seed: int, is_384: bool) -> dict:
    run_dir = suite_dir / arch / f"seed{seed}"
    done = json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))
    run_cfg_path = run_dir / "run_config.json"
    run_cfg = json.loads(run_cfg_path.read_text(encoding="utf-8")) if run_cfg_path.exists() else {}

    y_val = np.load(run_dir / "val_labels.npy")
    val_last_probs = np.load(run_dir / "val_last_probs.npy")
    val_best_probs = np.load(run_dir / "val_probs.npy")

    last_m = _eval_with_weighted_f1(y_val, val_last_probs)
    best_m = _eval_with_weighted_f1(y_val, val_best_probs)

    log_csv = run_dir / "training_log.csv"
    n_epochs = len(pd.read_csv(log_csv)) if log_csv.exists() else 55
    sec_per_ep = float(done["sec_per_epoch"])
    total_min = (sec_per_ep * n_epochs) / 60.0

    if is_384:
        train_m = _compute_or_load_train1500_384(arch, run_dir, suite_dir / "val_analysis_cache")
    else:
        cache_224 = MAIN_V1_DIR / "val_analysis_cache" / f"train1500_{arch}_seed{seed}_probs.npy"
        labels_224 = MAIN_V1_DIR / "val_analysis_cache" / "train_1500_labels.npy"
        y_tr = np.load(labels_224)
        p_tr = np.load(cache_224)
        train_m = _eval_with_weighted_f1(y_tr, p_tr)

    n_val, support = val_support(y_val)
    return {
        "arch": arch,
        "seed": seed,
        "n_val": n_val,
        "val_support": support,
        "recipe": done["recipe"],
        "input_size": 384 if is_384 else 224,
        "batch_size": run_cfg.get("batch_size", 32 if is_384 else 64),
        "total_params": int(done["total_params"]),
        "trainable_params": int(done["trainable_params"]),
        "n_epochs": int(n_epochs),
        "sec_per_epoch": sec_per_ep,
        "total_min": total_min,
        "last": last_m,
        "best": best_m,
        "train1500": train_m,
        "gap_macro_f1": float(train_m["macro_f1"] - last_m["macro_f1"]),
        "gap_balanced_accuracy": float(train_m["balanced_accuracy"] - last_m["balanced_accuracy"]),
    }


def generate_screen_report() -> dict:
    v2_runs = {}
    for arch in SCREEN_ARCHS:
        v2_runs[arch] = _load_single_run_metrics(SCREEN_V2_DIR, arch, seed=42, is_384=True)

    v1_runs = {}
    for arch in RES_COMPARE_ARCHS:
        v1_runs[arch] = _load_single_run_metrics(MAIN_V1_DIR, arch, seed=42, is_384=False)

    ranked_by_last_f1 = sorted(
        SCREEN_ARCHS,
        key=lambda a: (v2_runs[a]["last"]["macro_f1"], v2_runs[a]["last"]["balanced_accuracy"]),
        reverse=True,
    )
    top2_archs = ranked_by_last_f1[:2]

    supports = {(r["n_val"], tuple(r["val_support"].values())) for r in list(v2_runs.values()) + list(v1_runs.values())}
    if len(supports) != 1:
        raise RuntimeError(f"Las corridas no comparten las mismas etiquetas de val: {supports}")
    n_val = v2_runs[SCREEN_ARCHS[0]]["n_val"]
    support = v2_runs[SCREEN_ARCHS[0]]["val_support"]

    lines = [
        "# Cribado `main_v2_screen` (384×384, Validación) — Adenda v6.0",
        "",
        f"- **Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Commit Git:** `{_get_git_head()}`",
        "- **Receta:** `pretrained_v2` (`input_size: 384`, `batch_size: 32`, dos fases, `cosine_warmup` 1e-5 → 5e-5 → 1e-6 en 40 épocas, `sqrt_balanced`, BN congeladas en Fase 2, `LayerNorm` entrenables en `convnext_tiny`).",
        f"- **Protocolo y semilla:** `grouped` (`ham10000_grouped_seed42.csv`, `seed=42`, `N_val = {n_val:,}`).",
        "- **Estado del conjunto de test:** **INTACTO (0 lecturas de test)**.",
        "",
        "---",
        "",
        "## 1. Métricas Globales por Modelo en Validación (`seed42`, 384×384)",
        "",
        "### 1.1 Última Época (`last_model.keras` — Referencia Principal)",
        "",
        "| Modelo | Parámetros | Batch | Épocas | s/época | Min/corrida | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR | Train-1500 Macro-F1 | Brecha Train–Val (Macro-F1) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for arch in SCREEN_ARCHS:
        r = v2_runs[arch]
        m = r["last"]
        lines.append(
            f"| `{arch}` | {r['total_params']:,} | {r['batch_size']} | {r['n_epochs']} | "
            f"{r['sec_per_epoch']:.1f} | {r['total_min']:.2f} | "
            f"{m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"**{m['macro_f1']:.4f}** | {m['weighted_f1']:.4f} | "
            f"{m['mel_recall']:.4f} | {m['mel_auc']:.4f} | {m['macro_auc_ovr']:.4f} | "
            f"{r['train1500']['macro_f1']:.4f} | `{r['gap_macro_f1']:+.4f}` |"
        )

    lines.extend([
        "",
        "### 1.2 Mejor Checkpoint (`best_model.keras` — Referencia Complementaria)",
        "",
        "| Modelo | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in SCREEN_ARCHS:
        m = v2_runs[arch]["best"]
        lines.append(
            f"| `{arch}` | {m['accuracy']:.4f} | {m['balanced_accuracy']:.4f} | "
            f"**{m['macro_f1']:.4f}** | {m['weighted_f1']:.4f} | "
            f"{m['mel_recall']:.4f} | {m['mel_auc']:.4f} | {m['macro_auc_ovr']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. F1 por Clase en Validación (`seed42`, 384×384)",
        "",
        "### 2.1 Última Época (`last_model.keras`)",
        "",
        per_class_header(support),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in SCREEN_ARCHS:
        m = v2_runs[arch]["last"]
        pc = m["per_class"]
        lines.append(
            f"| `{arch}` | "
            + " | ".join(f"{pc[c]['f1']:.4f}" for c in CLASS_ORDER)
            + f" | **{m['macro_f1']:.4f}** | {m['weighted_f1']:.4f} |"
        )

    lines.extend([
        "",
        "### 2.2 Mejor Checkpoint (`best_model.keras`)",
        "",
        per_class_header(support),
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in SCREEN_ARCHS:
        m = v2_runs[arch]["best"]
        pc = m["per_class"]
        lines.append(
            f"| `{arch}` | "
            + " | ".join(f"{pc[c]['f1']:.4f}" for c in CLASS_ORDER)
            + f" | **{m['macro_f1']:.4f}** | {m['weighted_f1']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Brecha Train–Val (`1,500` Imágenes de Train sin Aumento vs Validación, Última Época)",
        "",
        "| Modelo | Train-1500 Macro-F1 | Val Macro-F1 | Brecha Macro-F1 (Train − Val) | Train-1500 Bal. Acc | Val Bal. Acc | Brecha Bal. Acc (Train − Val) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in SCREEN_ARCHS:
        r = v2_runs[arch]
        lines.append(
            f"| `{arch}` | {r['train1500']['macro_f1']:.4f} | {r['last']['macro_f1']:.4f} | "
            f"`{r['gap_macro_f1']:+.4f}` | {r['train1500']['balanced_accuracy']:.4f} | "
            f"{r['last']['balanced_accuracy']:.4f} | `{r['gap_balanced_accuracy']:+.4f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Efecto de la Resolución: `384×384` (`pretrained_v2`) vs `224×224` (`suite_main_v1`, `seed42`)",
        "",
        "### 4.1 Última Época (`last_model.keras`)",
        "",
        "| Modelo | Resolución | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | AUC Macro OvR | Brecha Train–Val F1 | s/época | Min/corrida |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in RES_COMPARE_ARCHS:
        r224 = v1_runs[arch]
        r384 = v2_runs[arch]
        m224 = r224["last"]
        m384 = r384["last"]
        lines.append(
            f"| `{arch}` | 224×224 | {m224['accuracy']:.4f} | {m224['balanced_accuracy']:.4f} | "
            f"{m224['macro_f1']:.4f} | {m224['weighted_f1']:.4f} | {m224['mel_recall']:.4f} | "
            f"{m224['mel_auc']:.4f} | {m224['macro_auc_ovr']:.4f} | `{r224['gap_macro_f1']:+.4f}` | "
            f"{r224['sec_per_epoch']:.1f} | {r224['total_min']:.2f} |"
        )
        lines.append(
            f"| `{arch}` | 384×384 | {m384['accuracy']:.4f} | {m384['balanced_accuracy']:.4f} | "
            f"**{m384['macro_f1']:.4f}** | {m384['weighted_f1']:.4f} | {m384['mel_recall']:.4f} | "
            f"{m384['mel_auc']:.4f} | {m384['macro_auc_ovr']:.4f} | `{r384['gap_macro_f1']:+.4f}` | "
            f"{r384['sec_per_epoch']:.1f} | {r384['total_min']:.2f} |"
        )
        lines.append(
            f"| **`Δ {arch} (384 − 224)`** | — | "
            f"`{m384['accuracy'] - m224['accuracy']:+.4f}` | "
            f"`{m384['balanced_accuracy'] - m224['balanced_accuracy']:+.4f}` | "
            f"**`{m384['macro_f1'] - m224['macro_f1']:+.4f}`** | "
            f"`{m384['weighted_f1'] - m224['weighted_f1']:+.4f}` | "
            f"`{m384['mel_recall'] - m224['mel_recall']:+.4f}` | "
            f"`{m384['mel_auc'] - m224['mel_auc']:+.4f}` | "
            f"`{m384['macro_auc_ovr'] - m224['macro_auc_ovr']:+.4f}` | "
            f"`{r384['gap_macro_f1'] - r224['gap_macro_f1']:+.4f}` | "
            f"`{r384['sec_per_epoch'] - r224['sec_per_epoch']:+.1f}` | "
            f"`{r384['total_min'] - r224['total_min']:+.2f}` |"
        )

    lines.extend([
        "",
        "### 4.2 Mejor Checkpoint (`best_model.keras`)",
        "",
        "| Modelo | Resolución | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | AUC Macro OvR |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in RES_COMPARE_ARCHS:
        m224 = v1_runs[arch]["best"]
        m384 = v2_runs[arch]["best"]
        lines.append(
            f"| `{arch}` | 224×224 | {m224['accuracy']:.4f} | {m224['balanced_accuracy']:.4f} | "
            f"{m224['macro_f1']:.4f} | {m224['weighted_f1']:.4f} | {m224['mel_recall']:.4f} | "
            f"{m224['mel_auc']:.4f} | {m224['macro_auc_ovr']:.4f} |"
        )
        lines.append(
            f"| `{arch}` | 384×384 | {m384['accuracy']:.4f} | {m384['balanced_accuracy']:.4f} | "
            f"**{m384['macro_f1']:.4f}** | {m384['weighted_f1']:.4f} | {m384['mel_recall']:.4f} | "
            f"{m384['mel_auc']:.4f} | {m384['macro_auc_ovr']:.4f} |"
        )
        lines.append(
            f"| **`Δ {arch} (384 − 224)`** | — | "
            f"`{m384['accuracy'] - m224['accuracy']:+.4f}` | "
            f"`{m384['balanced_accuracy'] - m224['balanced_accuracy']:+.4f}` | "
            f"**`{m384['macro_f1'] - m224['macro_f1']:+.4f}`** | "
            f"`{m384['weighted_f1'] - m224['weighted_f1']:+.4f}` | "
            f"`{m384['mel_recall'] - m224['mel_recall']:+.4f}` | "
            f"`{m384['mel_auc'] - m224['mel_auc']:+.4f}` | "
            f"`{m384['macro_auc_ovr'] - m224['macro_auc_ovr']:+.4f}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 5. Curva de Melanoma (`mel`): AUC MEL, Fila `mel` de la Matriz de Confusión y Umbrales de Sensibilidad (`seed42`, 384×384)",
        "",
        "### 5.1 AUC MEL y Fila `mel` de la Matriz de Confusión (`n_mel = 159` casos reales en Validación, `argmax`)",
        "",
        "#### Última Época (`last_model.keras`)",
        "",
        "| Modelo | AUC MEL | Sens. MEL | Espec. MEL | Prec. MEL | Pred → `akiec` | Pred → `bcc` | Pred → `bkl` | Pred → `df` | **Pred → `mel` (TP)** | Pred → `nv` (FN→nv) | Pred → `vasc` | Total `mel` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in SCREEN_ARCHS:
        m = v2_runs[arch]["last"]
        row = m["mel_cm_row"]
        lines.append(
            f"| `{arch}` | **{m['mel_auc']:.4f}** | {m['mel_recall']:.4f} | "
            f"{m['mel_specificity']:.4f} | {m['mel_precision']:.4f} | "
            f"{row['akiec']} | {row['bcc']} | {row['bkl']} | {row['df']} | "
            f"**{row['mel']}** | {row['nv']} | {row['vasc']} | {sum(row.values())} |"
        )

    lines.extend([
        "",
        "#### Mejor Checkpoint (`best_model.keras`)",
        "",
        "| Modelo | AUC MEL | Sens. MEL | Espec. MEL | Prec. MEL | Pred → `akiec` | Pred → `bcc` | Pred → `bkl` | Pred → `df` | **Pred → `mel` (TP)** | Pred → `nv` (FN→nv) | Pred → `vasc` | Total `mel` |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for arch in SCREEN_ARCHS:
        m = v2_runs[arch]["best"]
        row = m["mel_cm_row"]
        lines.append(
            f"| `{arch}` | **{m['mel_auc']:.4f}** | {m['mel_recall']:.4f} | "
            f"{m['mel_specificity']:.4f} | {m['mel_precision']:.4f} | "
            f"{row['akiec']} | {row['bcc']} | {row['bkl']} | {row['df']} | "
            f"**{row['mel']}** | {row['nv']} | {row['vasc']} | {sum(row.values())} |"
        )

    lines.extend([
        "",
        "### 5.2 Umbrales en la Curva de Operación de Melanoma (`Sens. MEL ≥ 0.65 / ≥ 0.80 / ≥ 0.90`)",
        "",
        "Regla de decisión por umbral: predecir `mel` si $P(\\text{mel}) \\ge t$; en caso contrario, asignar $\\arg\\max_c P(c)$.",
        "",
        "#### Última Época (`last_model.keras`)",
        "",
        "| Modelo | Objetivo Sens. MEL | Umbral `t` | Sens. MEL | Espec. MEL | Prec. MEL | Macro-F1 | Balanced Acc | Accuracy | Gate (val) |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])

    for arch in SCREEN_ARCHS:
        tp = v2_runs[arch]["last"]["mel_frontier"]["target_points"]
        for target_str in ("0.65", "0.80", "0.90"):
            pt = tp[target_str]
            gate_badge = "PASS" if pt["passes_gate"] else "FAIL"
            t_str = f"{pt['threshold']:.4f}" if pt["threshold"] >= 0.001 else f"{pt['threshold']:.6f}"
            lines.append(
                f"| `{arch}` | `≥ {target_str}` | `{t_str}` | "
                f"**{pt['mel_recall']:.4f}** | {pt['mel_specificity']:.4f} | "
                f"{pt['mel_precision']:.4f} | **{pt['macro_f1']:.4f}** | "
                f"{pt['balanced_accuracy']:.4f} | {pt['accuracy']:.4f} | `{gate_badge}` |"
            )

    lines.extend([
        "",
        "#### Mejor Checkpoint (`best_model.keras`)",
        "",
        "| Modelo | Objetivo Sens. MEL | Umbral `t` | Sens. MEL | Espec. MEL | Prec. MEL | Macro-F1 | Balanced Acc | Accuracy | Gate (val) |",
        "|---|:---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
    ])

    for arch in SCREEN_ARCHS:
        tp = v2_runs[arch]["best"]["mel_frontier"]["target_points"]
        for target_str in ("0.65", "0.80", "0.90"):
            pt = tp[target_str]
            gate_badge = "PASS" if pt["passes_gate"] else "FAIL"
            t_str = f"{pt['threshold']:.4f}" if pt["threshold"] >= 0.001 else f"{pt['threshold']:.6f}"
            lines.append(
                f"| `{arch}` | `≥ {target_str}` | `{t_str}` | "
                f"**{pt['mel_recall']:.4f}** | {pt['mel_specificity']:.4f} | "
                f"{pt['mel_precision']:.4f} | **{pt['macro_f1']:.4f}** | "
                f"{pt['balanced_accuracy']:.4f} | {pt['accuracy']:.4f} | `{gate_badge}` |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 6. Ranking y Selección de los Modelos por Macro-F1 de Última Época",
        "",
        "| Posición | Modelo | Macro-F1 (Últ. Época) | Balanced Acc (Últ. Época) | Weighted-F1 (Últ. Época) | Accuracy (Últ. Época) | Macro-F1 (Mejor Ckpt) |",
        "|:---:|---|---:|---:|---:|---:|---:|",
    ])

    for rank, arch in enumerate(ranked_by_last_f1, 1):
        r = v2_runs[arch]
        m = r["last"]
        b = r["best"]
        badge = " **(Top-2)**" if rank <= 2 else ""
        lines.append(
            f"| **{rank}** | `{arch}`{badge} | **{m['macro_f1']:.4f}** | "
            f"{m['balanced_accuracy']:.4f} | {m['weighted_f1']:.4f} | "
            f"{m['accuracy']:.4f} | {b['macro_f1']:.4f} |"
        )

    lines.extend([
        "",
        f"- **Los dos modelos con mayor Macro-F1 de última época en `main_v2_screen` (384×384) son:** "
        f"**`{top2_archs[0]}`** (`Macro-F1 = {v2_runs[top2_archs[0]]['last']['macro_f1']:.4f}`) y "
        f"**`{top2_archs[1]}`** (`Macro-F1 = {v2_runs[top2_archs[1]]['last']['macro_f1']:.4f}`).",
        f"- **Los tres modelos seleccionados para `suite_main_v2` (semillas 43 y 44) son:** "
        f"`mobilenetv3`, `efficientnetv2s` y `densenet121` (`convnext_tiny` queda fuera al ser último en Macro-F1 de última época).",
        "",
    ])

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return {
        "top2_archs": top2_archs,
        "ranked_by_last_f1": ranked_by_last_f1,
        "v2_runs": v2_runs,
        "v1_runs": v1_runs,
    }


if __name__ == "__main__":
    generate_screen_report()

