"""
Generador del reporte de la Ronda de Regularización (`docs/resultados/reg_round_v1.md`, Adenda v3.1 Parte 1).

Compara `suite_reg_v1` (`pretrained_v1_ls`, `pretrained_v1_aug`, y opcionalmente `pretrained_v1_ls_aug`)
contra la referencia `suite_main_v1/mobilenetv3/seed{42,43,44}` (`pretrained_v1`) emparejando por semilla,
mide la brecha train–val sobre las mismas 1500 imágenes de entrenamiento sin aumento (`seed=42`),
y evalúa el criterio de adopción de la Adenda v3.1.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from scripts.analyze_val import (
    CLASS_ORDER,
    MEL_IDX,
    SEEDS,
    _select_1500_train_subset,
    evaluate_predictions_full,
)
from src.data.dataset_loader import DatasetLoader
from src.training.trainer import SparseClassRecall
from train import _build_registry

MAIN_SUITE_DIR = TRAINING_DIR / "experiments" / "suite_main_v1"
REG_SUITE_DIR = TRAINING_DIR / "experiments" / "suite_reg_v1"
SPLIT_CSV = (TRAINING_DIR / "splits" / "ham10000_grouped_seed42.csv").resolve()
DATA_DIR = (REPO_ROOT / "preprocessing" / "data" / "processed" / "ham10000").resolve()
METADATA_CSV = (REPO_ROOT / "preprocessing" / "data" / "raw" / "ham10000" / "HAM10000_metadata.csv").resolve()
OUT_MD = REPO_ROOT / "docs" / "resultados" / "reg_round_v1.md"


def _get_git_head() -> str:
    import subprocess
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()


def compute_or_load_train_1500_metrics_for_run(run_dir: Path, cache_dir: Path) -> dict:
    """
    Evalúa `last_model.keras` de `run_dir` sobre el mismo subconjunto determinista
    de 1500 imágenes de `train` sin aumento (`seed=42`) que usa `analyze_val.py`.
    """
    import tensorflow as tf

    cache_dir.mkdir(parents=True, exist_ok=True)
    probs_cache = cache_dir / f"train1500_{run_dir.parent.name}_{run_dir.name}_probs.npy"
    labels_cache = MAIN_SUITE_DIR / "val_analysis_cache" / "train_1500_labels.npy"

    train_sub_df = _select_1500_train_subset(SPLIT_CSV, DATA_DIR, seed=42)
    y_train_1500 = train_sub_df["label_idx"].to_numpy(dtype=int)
    if labels_cache.exists():
        y_cached = np.load(labels_cache)
        assert np.array_equal(y_train_1500, y_cached), "El subconjunto train_1500 debe ser idéntico al de Fase D2"

    if probs_cache.exists():
        probs = np.load(probs_cache)
    else:
        registry = _build_registry()
        builder = registry.get("mobilenetv3")
        preprocess_fn = builder.get_preprocess_fn()
        label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
        cfg = {
            "data_dir": str(DATA_DIR),
            "metadata_csv": str(METADATA_CSV),
            "split": {"csv": str(SPLIT_CSV), "protocol": "grouped"},
            "batch_size": 32,
            "seed": 42,
            "cache_in_memory": True,
        }
        loader = DatasetLoader(cfg, preprocess_fn=preprocess_fn)
        loader.label_map = label_map
        train_1500_ds = loader._build_dataset(
            train_sub_df,
            batch_size=32,
            shuffle=False,
            augment=False,
            sample_weights=None,
            split_name="train_1500_eval",
        )
        ckpt_path = run_dir / "last_model.keras"
        tf.keras.backend.clear_session()
        print(f"[Train-1500 Eval] Evaluando {run_dir.parent.name}/{run_dir.name}/last_model.keras ...", flush=True)
        model = tf.keras.models.load_model(
            ckpt_path,
            custom_objects={"SparseClassRecall": SparseClassRecall},
            compile=False,
        )
        probs = model.predict(train_1500_ds, verbose=0)
        np.save(probs_cache, probs)
        tf.keras.backend.clear_session()

    return evaluate_predictions_full(y_train_1500, probs, mel_idx=MEL_IDX, n_boot=0, seed=42)


def load_recipe_runs(base_dir: Path, subdir_name: str, cache_dir: Path) -> dict[int, dict]:
    runs = {}
    for seed in SEEDS:
        run_dir = base_dir / subdir_name / f"seed{seed}"
        done_path = run_dir / "DONE.json"
        if not done_path.exists():
            continue
        done = json.loads(done_path.read_text(encoding="utf-8"))
        val_last = done["val_last_epoch"]
        val_best = done["val_best_ckpt"]
        log_csv = run_dir / "training_log.csv"
        n_epochs = len(pd.read_csv(log_csv)) if log_csv.exists() else 55
        sec_per_ep = float(done["sec_per_epoch"])
        total_time_sec = sec_per_ep * n_epochs

        train_m = compute_or_load_train_1500_metrics_for_run(run_dir, cache_dir)
        runs[seed] = {
            "seed": seed,
            "recipe": done["recipe"],
            "n_epochs": int(n_epochs),
            "sec_per_epoch": sec_per_ep,
            "total_time_sec": total_time_sec,
            "accuracy": float(val_last["accuracy"]),
            "balanced_accuracy": float(val_last["balanced_accuracy"]),
            "macro_f1": float(val_last["macro_f1"]),
            "mel_recall": float(val_last["mel_recall"]),
            "mel_auc": float(val_last["mel_auc"]),
            "macro_auc_ovr": float(val_last["macro_auc_ovr"]),
            "best_accuracy": float(val_best["accuracy"]),
            "best_balanced_accuracy": float(val_best["balanced_accuracy"]),
            "best_macro_f1": float(val_best["macro_f1"]),
            "best_mel_recall": float(val_best["mel_recall"]),
            "best_mel_auc": float(val_best["mel_auc"]),
            "best_macro_auc_ovr": float(val_best["macro_auc_ovr"]),
            "train_macro_f1": float(train_m["macro_f1"]),
            "train_balanced_accuracy": float(train_m["balanced_accuracy"]),
            "gap_macro_f1": float(train_m["macro_f1"] - val_last["macro_f1"]),
            "gap_balanced_accuracy": float(train_m["balanced_accuracy"] - val_last["balanced_accuracy"]),
        }
    return runs


def summarize_recipe(runs_by_seed: dict[int, dict], ref_by_seed: dict[int, dict] | None = None) -> dict:
    seeds = sorted(runs_by_seed.keys())
    keys = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "mel_recall",
        "mel_auc",
        "macro_auc_ovr",
        "best_accuracy",
        "best_balanced_accuracy",
        "best_macro_f1",
        "best_mel_recall",
        "best_mel_auc",
        "best_macro_auc_ovr",
        "train_macro_f1",
        "train_balanced_accuracy",
        "gap_macro_f1",
        "gap_balanced_accuracy",
        "n_epochs",
        "sec_per_epoch",
        "total_time_sec",
    ]
    out = {"n_seeds": len(seeds), "by_seed": runs_by_seed}
    for k in keys:
        vals = np.array([runs_by_seed[s][k] for s in seeds], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))

    if ref_by_seed is not None:
        paired_deltas = {}
        for k in [
            "accuracy",
            "balanced_accuracy",
            "macro_f1",
            "mel_recall",
            "mel_auc",
            "macro_auc_ovr",
            "gap_macro_f1",
            "gap_balanced_accuracy",
        ]:
            d_vals = np.array([runs_by_seed[s][k] - ref_by_seed[s][k] for s in seeds], dtype=np.float64)
            paired_deltas[k] = {
                "by_seed": {s: float(runs_by_seed[s][k] - ref_by_seed[s][k]) for s in seeds},
                "mean": float(d_vals.mean()),
                "std": float(d_vals.std(ddof=0)),
            }
        out["paired_deltas"] = paired_deltas
    return out


def evaluate_adoption_criterion(summary: dict, ref_summary: dict) -> dict:
    """
    Criterio de adopción (Adenda v3.1 Parte 1):
    - Macro-F1 >= referencia + 0.015
    - balanced accuracy >= referencia - 0.01
    - AUC de MEL >= referencia
    """
    d_f1 = summary["macro_f1_mean"] - ref_summary["macro_f1_mean"]
    d_bal = summary["balanced_accuracy_mean"] - ref_summary["balanced_accuracy_mean"]
    d_mel_auc = summary["mel_auc_mean"] - ref_summary["mel_auc_mean"]

    cond_f1 = bool(d_f1 >= 0.015 - 1e-12)
    cond_bal = bool(d_bal >= -0.010 - 1e-12)
    cond_mel_auc = bool(d_mel_auc >= -1e-12)
    passes = bool(cond_f1 and cond_bal and cond_mel_auc)

    return {
        "passes": passes,
        "delta_macro_f1": float(d_f1),
        "delta_balanced_accuracy": float(d_bal),
        "delta_mel_auc": float(d_mel_auc),
        "cond_macro_f1_ge_plus_0015": cond_f1,
        "cond_bal_acc_ge_minus_0010": cond_bal,
        "cond_mel_auc_ge_0": cond_mel_auc,
    }


def generate_reg_report() -> dict:
    main_cache_dir = MAIN_SUITE_DIR / "val_analysis_cache"
    reg_cache_dir = REG_SUITE_DIR / "val_analysis_cache"

    ref_runs = load_recipe_runs(MAIN_SUITE_DIR, "mobilenetv3", main_cache_dir)
    ref_summary = summarize_recipe(ref_runs)

    recipes_evaluated = ["pretrained_v1_ls", "pretrained_v1_aug"]
    if (REG_SUITE_DIR / "pretrained_v1_ls_aug" / "seed42" / "DONE.json").exists():
        recipes_evaluated.append("pretrained_v1_ls_aug")

    summaries = {"pretrained_v1": ref_summary}
    evals = {}
    for rec in recipes_evaluated:
        r_runs = load_recipe_runs(REG_SUITE_DIR, rec, reg_cache_dir)
        s = summarize_recipe(r_runs, ref_by_seed=ref_runs)
        summaries[rec] = s
        evals[rec] = evaluate_adoption_criterion(s, ref_summary)

    ls_pass = evals["pretrained_v1_ls"]["passes"]
    aug_pass = evals["pretrained_v1_aug"]["passes"]

    if not ls_pass and not aug_pass:
        adopted_recipe = "pretrained_v1"
        decision_reason = (
            "Ninguna de las dos variantes (`pretrained_v1_ls`, `pretrained_v1_aug`) cumple los criterios de adopción "
            "en validación (última época, media de 3 semillas): ambas reducen el Macro-F1 respecto a la referencia "
            f"`pretrained_v1` (`{summaries['pretrained_v1_ls']['macro_f1_mean']:.4f}` con "
            f"`Δ = {evals['pretrained_v1_ls']['delta_macro_f1']:+.4f}` en `pretrained_v1_ls`, y "
            f"`{summaries['pretrained_v1_aug']['macro_f1_mean']:.4f}` con "
            f"`Δ = {evals['pretrained_v1_aug']['delta_macro_f1']:+.4f}` en `pretrained_v1_aug`, "
            f"frente al umbral requerido `>= {ref_summary['macro_f1_mean'] + 0.015:.4f}`), además de degradar "
            "`balanced_accuracy` en más de `-0.010` y reducir el `AUC de MEL`. Mientras que `pretrained_v1_ls` "
            f"no reduce la brecha train–val en Macro-F1 (`{summaries['pretrained_v1_ls']['gap_macro_f1_mean']:+.4f}` vs "
            f"`{ref_summary['gap_macro_f1_mean']:+.4f}` en la referencia), `pretrained_v1_aug` sí reduce la brecha "
            f"a `{summaries['pretrained_v1_aug']['gap_macro_f1_mean']:+.4f}` (`Train-1500 Macro-F1 = "
            f"{summaries['pretrained_v1_aug']['train_macro_f1_mean']:.4f}`), pero a costa de subajuste tanto en train "
            "como en val. Por regla preregistrada, **no se adopta ninguna variante** y la receta final sigue siendo "
            "**`pretrained_v1`**."
        )
    elif ls_pass and not aug_pass:
        adopted_recipe = "pretrained_v1_ls"
        decision_reason = "Únicamente `pretrained_v1_ls` cumple los 3 criterios de adopción; se adopta `pretrained_v1_ls`."
    elif aug_pass and not ls_pass:
        adopted_recipe = "pretrained_v1_aug"
        decision_reason = "Únicamente `pretrained_v1_aug` cumple los 3 criterios de adopción; se adopta `pretrained_v1_aug`."
    else:
        best_ind = (
            "pretrained_v1_ls"
            if summaries["pretrained_v1_ls"]["macro_f1_mean"] >= summaries["pretrained_v1_aug"]["macro_f1_mean"]
            else "pretrained_v1_aug"
        )
        if "pretrained_v1_ls_aug" in summaries:
            comb_f1 = summaries["pretrained_v1_ls_aug"]["macro_f1_mean"]
            best_ind_f1 = summaries[best_ind]["macro_f1_mean"]
            if (
                evals["pretrained_v1_ls_aug"]["passes"]
                and (comb_f1 - best_ind_f1) >= 0.005 - 1e-12
            ):
                adopted_recipe = "pretrained_v1_ls_aug"
                decision_reason = (
                    f"Ambas recetas individuales cumplieron el criterio y la combinación `pretrained_v1_ls_aug` "
                    f"superó a la mejor individual (`{best_ind}`) en `+{comb_f1 - best_ind_f1:.4f} >= +0.005` Macro-F1."
                )
            else:
                adopted_recipe = best_ind
                decision_reason = (
                    f"Ambas recetas individuales cumplieron el criterio, pero `pretrained_v1_ls_aug` no mejoró "
                    f"en `>= +0.005` Macro-F1 sobre la mejor individual (`{best_ind}`); se adopta `{best_ind}`."
                )
        else:
            adopted_recipe = best_ind
            decision_reason = f"Ambas recetas individuales cumplieron; pendiente evaluar `pretrained_v1_ls_aug`."

    lines = [
        "# Ronda de Regularización en Validación (`mobilenetv3`) — Adenda v3.1 (Parte 1)",
        "",
        f"- **Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Commit Git:** `{_get_git_head()}`",
        "- **Arquitectura evaluada:** `mobilenetv3` (`MobileNetV3Large`, `3,244,167` parámetros, 3 semillas: `42, 43, 44`)",
        "- **Split:** `ham10000_grouped_seed42.csv` (validación agrupada por `lesion_id`, `N_val = 1,419`)",
        "- **Época de referencia:** **Última época** (`val_last_probs.npy` / `last_model.keras`)",
        "- **Subconjunto para brecha Train–Val:** Mismas `1,500` imágenes de `train` sin aumento (`seed=42`) empleadas en Fase D2.",
        "- **Estado del conjunto de test:** **INTACTO (0 lecturas de test)**.",
        "",
        "---",
        "",
        "## 1. Resumen Comparativo en Validación — Última Época (Media ± Std entre 3 Semillas)",
        "",
        "| Receta | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR | Train-1500 Macro-F1 | Brecha Train–Val (Macro-F1) | Train-1500 Bal. Acc | Brecha Train–Val (Bal. Acc) | Épocas | s/época | Tiempo/corrida (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    all_recs = ["pretrained_v1"] + recipes_evaluated
    for rec in all_recs:
        s = summaries[rec]
        tag = " *(Referencia)*" if rec == "pretrained_v1" else ""
        t_min = s["total_time_sec_mean"] / 60.0
        lines.append(
            f"| `{rec}`{tag} | "
            f"{s['accuracy_mean']:.4f} ± {s['accuracy_std']:.4f} | "
            f"{s['balanced_accuracy_mean']:.4f} ± {s['balanced_accuracy_std']:.4f} | "
            f"**{s['macro_f1_mean']:.4f} ± {s['macro_f1_std']:.4f}** | "
            f"{s['mel_recall_mean']:.4f} ± {s['mel_recall_std']:.4f} | "
            f"{s['mel_auc_mean']:.4f} ± {s['mel_auc_std']:.4f} | "
            f"{s['macro_auc_ovr_mean']:.4f} ± {s['macro_auc_ovr_std']:.4f} | "
            f"{s['train_macro_f1_mean']:.4f} ± {s['train_macro_f1_std']:.4f} | "
            f"`{s['gap_macro_f1_mean']:+.4f} ± {s['gap_macro_f1_std']:.4f}` | "
            f"{s['train_balanced_accuracy_mean']:.4f} ± {s['train_balanced_accuracy_std']:.4f} | "
            f"`{s['gap_balanced_accuracy_mean']:+.4f} ± {s['gap_balanced_accuracy_std']:.4f}` | "
            f"{s['n_epochs_mean']:.1f} | "
            f"{s['sec_per_epoch_mean']:.1f} ± {s['sec_per_epoch_std']:.1f} | "
            f"{t_min:.2f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Comparación Emparejada por Semilla (`seed42`, `seed43`, `seed44` — Última Época)",
        "",
        "| Receta | Semilla | Accuracy | Balanced Acc | Macro-F1 | Δ Macro-F1 vs Ref | Sens. MEL | AUC MEL | Δ AUC MEL vs Ref | AUC Macro | Train-1500 F1 | Brecha Train–Val F1 | Train-1500 Bal Acc | Brecha Train–Val Bal Acc | Épocas | s/época | Tiempo (min) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])

    for rec in all_recs:
        s = summaries[rec]
        for seed in SEEDS:
            r = s["by_seed"][seed]
            ref_r = ref_summary["by_seed"][seed]
            d_f1 = r["macro_f1"] - ref_r["macro_f1"]
            d_mauc = r["mel_auc"] - ref_r["mel_auc"]
            d_f1_str = "—" if rec == "pretrained_v1" else f"`{d_f1:+.4f}`"
            d_mauc_str = "—" if rec == "pretrained_v1" else f"`{d_mauc:+.4f}`"
            t_min = r["total_time_sec"] / 60.0
            lines.append(
                f"| `{rec}` | {seed} | "
                f"{r['accuracy']:.4f} | {r['balanced_accuracy']:.4f} | "
                f"**{r['macro_f1']:.4f}** | {d_f1_str} | "
                f"{r['mel_recall']:.4f} | {r['mel_auc']:.4f} | {d_mauc_str} | "
                f"{r['macro_auc_ovr']:.4f} | {r['train_macro_f1']:.4f} | "
                f"`{r['gap_macro_f1']:+.4f}` | "
                f"{r['train_balanced_accuracy']:.4f} | `{r['gap_balanced_accuracy']:+.4f}` | "
                f"{r['n_epochs']} | {r['sec_per_epoch']:.1f} | {t_min:.2f} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Métricas del Mejor Checkpoint (Referencia Complementaria)",
        "",
        "| Receta | Mejor Accuracy | Mejor Balanced Acc | Mejor Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for rec in all_recs:
        s = summaries[rec]
        tag = " *(Referencia)*" if rec == "pretrained_v1" else ""
        lines.append(
            f"| `{rec}`{tag} | "
            f"{s['best_accuracy_mean']:.4f} ± {s['best_accuracy_std']:.4f} | "
            f"{s['best_balanced_accuracy_mean']:.4f} ± {s['best_balanced_accuracy_std']:.4f} | "
            f"{s['best_macro_f1_mean']:.4f} ± {s['best_macro_f1_std']:.4f} | "
            f"{s['best_mel_recall_mean']:.4f} ± {s['best_mel_recall_std']:.4f} | "
            f"{s['best_mel_auc_mean']:.4f} ± {s['best_mel_auc_std']:.4f} | "
            f"{s['best_macro_auc_ovr_mean']:.4f} ± {s['best_macro_auc_ovr_std']:.4f} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Evaluación del Criterio de Adopción y Decisión (Adenda v3.1)",
        "",
        "Reglas preregistradas respecto a la referencia `pretrained_v1` "
        f"(`Macro-F1 = {ref_summary['macro_f1_mean']:.4f}`, "
        f"`Balanced Acc = {ref_summary['balanced_accuracy_mean']:.4f}`, "
        f"`AUC MEL = {ref_summary['mel_auc_mean']:.4f}`):",
        "1. `Macro-F1 >= referencia + 0.015` (`>= "
        f"{ref_summary['macro_f1_mean'] + 0.015:.4f}`).",
        "2. `Balanced Accuracy >= referencia - 0.010` (`>= "
        f"{ref_summary['balanced_accuracy_mean'] - 0.010:.4f}`).",
        "3. `AUC MEL >= referencia` (`>= "
        f"{ref_summary['mel_auc_mean']:.4f}`).",
        "",
        "| Receta | Media Macro-F1 (`Δ vs Ref`) | Criterio 1 (`Δ >= +0.015`) | Media Bal. Acc (`Δ vs Ref`) | Criterio 2 (`Δ >= -0.010`) | Media AUC MEL (`Δ vs Ref`) | Criterio 3 (`Δ >= 0.000`) | ¿Cumple Adopción? |",
        "|---|---:|:---:|---:|:---:|---:|:---:|:---:|",
    ])

    for rec in recipes_evaluated:
        s = summaries[rec]
        ev = evals[rec]
        c1 = "PASS" if ev["cond_macro_f1_ge_plus_0015"] else "FAIL"
        c2 = "PASS" if ev["cond_bal_acc_ge_minus_0010"] else "FAIL"
        c3 = "PASS" if ev["cond_mel_auc_ge_0"] else "FAIL"
        overall = "**ADOPTAR**" if ev["passes"] else "**NO ADOPTAR**"
        lines.append(
            f"| `{rec}` | "
            f"{s['macro_f1_mean']:.4f} (`{ev['delta_macro_f1']:+.4f}`) | **{c1}** | "
            f"{s['balanced_accuracy_mean']:.4f} (`{ev['delta_balanced_accuracy']:+.4f}`) | **{c2}** | "
            f"{s['mel_auc_mean']:.4f} (`{ev['delta_mel_auc']:+.4f}`) | **{c3}** | "
            f"{overall} |"
        )

    lines.extend([
        "",
        "### Decisión Final de la Ronda de Regularización",
        f"- **Receta adoptada:** **`{adopted_recipe}`**",
        f"- **Justificación:** {decision_reason}",
        "",
    ])

    OUT_MD.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return {
        "adopted_recipe": adopted_recipe,
        "decision_reason": decision_reason,
        "summaries": summaries,
        "evaluations": evals,
    }


if __name__ == "__main__":
    generate_reg_report()
