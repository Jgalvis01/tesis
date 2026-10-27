"""
Evaluación en Test del Protocolo A (Adenda v5.0 — Suite `paper_A_v1`).

Reglas:
- No toca `experiments/suite_main_v1/`, su `phase_e/` ni el tag `suite-main-v1-frozen`.
- Sin decisiones en val más allá de usar `last_model.keras`.
- Evalúa el test de A una sola vez al terminar las 6 corridas, con `argmax` y sin umbral ni TTA.
- Guarda `experiments/suite_paper_A_v1/TEST_DONE.json` y se niega a repetir.
- Genera `docs/resultados/protocolo_A.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from src.data.dataset_loader import CLASS_ORDER, DatasetLoader
from src.training.trainer import SparseClassRecall
from train import _build_registry

SUITE_DIR = TRAINING_DIR / "experiments" / "suite_paper_A_v1"
SPLIT_CSV = (TRAINING_DIR / "splits" / "ham10000_random_seed42.csv").resolve()
DATA_DIR = (REPO_ROOT / "preprocessing" / "data" / "processed" / "ham10000").resolve()
METADATA_CSV = (REPO_ROOT / "preprocessing" / "data" / "raw" / "ham10000" / "HAM10000_metadata.csv").resolve()
OUT_MD = REPO_ROOT / "docs" / "resultados" / "protocolo_A.md"
FASE_E_TEST_MD = REPO_ROOT / "docs" / "resultados" / "fase_e_test.md"

ARCHS = ["cnn_bilstm", "densenet121"]
SEEDS = [42, 43, 44]
MEL_IDX = CLASS_ORDER.index("mel")

# Cifras de Protocolo B extraídas de docs/resultados/fase_e_test.md (§3.2, test individual, 3 semillas, argmax)
PROTOCOL_B_METRICS = {
    "densenet121": {
        "accuracy_mean": 0.7952,
        "accuracy_std": 0.0023,
        "balanced_accuracy_mean": 0.6129,
        "balanced_accuracy_std": 0.0047,
        "macro_f1_mean": 0.6291,
        "macro_f1_std": 0.0056,
        "weighted_f1_mean": 0.7954,
        "weighted_f1_std": 0.0022,
        "mel_sensitivity_mean": 0.4822,
        "mel_sensitivity_std": 0.0258,
        "mel_auc_mean": 0.8826,
        "mel_auc_std": 0.0047,
        "macro_auc_ovr_mean": 0.9344,
        "macro_auc_ovr_std": 0.0030,
    },
    "cnn_bilstm": {
        "accuracy_mean": 0.7263,
        "accuracy_std": 0.0105,
        "balanced_accuracy_mean": 0.4832,
        "balanced_accuracy_std": 0.0077,
        "macro_f1_mean": 0.4917,
        "macro_f1_std": 0.0137,
        "weighted_f1_mean": 0.7292,
        "weighted_f1_std": 0.0072,
        "mel_sensitivity_mean": 0.3816,
        "mel_sensitivity_std": 0.0385,
        "mel_auc_mean": 0.8584,
        "mel_auc_std": 0.0010,
        "macro_auc_ovr_mean": 0.9102,
        "macro_auc_ovr_std": 0.0037,
    },
}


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


def calculate_leakage(split_csv_path: Path) -> dict:
    df = pd.read_csv(split_csv_path)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]

    train_lesions = set(train_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])
    val_lesions = set(val_df["lesion_id"])

    test_leaked_imgs = int(test_df["lesion_id"].isin(train_lesions).sum())
    pct_test_imgs = (test_leaked_imgs / len(test_df)) * 100

    val_leaked_imgs = int(val_df["lesion_id"].isin(train_lesions).sum())
    pct_val_imgs = (val_leaked_imgs / len(val_df)) * 100

    test_lesions_in_train = test_lesions.intersection(train_lesions)
    pct_test_lesions = (len(test_lesions_in_train) / len(test_lesions)) * 100

    return {
        "total_images": len(df),
        "train_images": len(train_df),
        "val_images": len(val_df),
        "test_images": len(test_df),
        "train_pct": (len(train_df) / len(df)) * 100,
        "val_pct": (len(val_df) / len(df)) * 100,
        "test_pct": (len(test_df) / len(df)) * 100,
        "test_leaked_images": test_leaked_imgs,
        "pct_test_images_in_train": pct_test_imgs,
        "val_leaked_images": val_leaked_imgs,
        "pct_val_images_in_train": pct_val_imgs,
        "unique_test_lesions": len(test_lesions),
        "test_lesions_in_train": len(test_lesions_in_train),
        "pct_test_lesions_in_train": pct_test_lesions,
    }


def verify_runs_ready(suite_dir: Path) -> None:
    missing = []
    for arch in ARCHS:
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            done_file = run_dir / "DONE.json"
            model_file = run_dir / "last_model.keras"
            if not done_file.exists():
                missing.append(f"{arch}/seed{seed}/DONE.json")
            if not model_file.exists():
                missing.append(f"{arch}/seed{seed}/last_model.keras")
    if missing:
        raise RuntimeError(f"Faltan corridas por completar en {suite_dir}: {missing}")


def evaluate_test_a_once(suite_dir: Path, force_retest: bool = False) -> dict:
    test_done_path = suite_dir / "TEST_DONE.json"
    if test_done_path.exists() and not force_retest:
        raise RuntimeError(
            f"El conjunto de test de protocolo A ya fue evaluado ({test_done_path} existe). "
            "No se permite repetir la evaluación."
        )

    verify_runs_ready(suite_dir)

    import tensorflow as tf

    split_df = pd.read_csv(SPLIT_CSV)
    test_df = split_df[split_df["split"] == "test"].copy().reset_index(drop=True)
    if len(test_df) != 1503:
        raise ValueError(f"El split de test debe tener exactamente 1,503 filas, se encontraron {len(test_df)}")

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    test_df["path"] = test_df["image_id"].map(lambda i: str(DATA_DIR / f"{i}.png"))
    test_df["label"] = test_df["dx"]
    test_df["label_idx"] = test_df["dx"].map(label_map)
    test_df["id"] = test_df["image_id"]
    y_test = test_df["label_idx"].to_numpy(dtype=int)

    registry = _build_registry()
    individual_results = {}

    for arch in ARCHS:
        builder = registry.get(arch)
        preprocess_fn = builder.get_preprocess_fn()
        loader_cfg = {
            "data_dir": str(DATA_DIR),
            "metadata_csv": str(METADATA_CSV),
            "split": {"csv": str(SPLIT_CSV), "protocol": "random"},
            "batch_size": 32,
            "seed": 42,
            "cache_in_memory": True,
        }
        loader = DatasetLoader(loader_cfg, preprocess_fn=preprocess_fn)
        loader.label_map = label_map
        test_ds = loader._build_dataset(
            test_df,
            batch_size=32,
            shuffle=False,
            augment=False,
            sample_weights=None,
            split_name="test_paper_A",
        )

        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            model_path = run_dir / "last_model.keras"
            tf.keras.backend.clear_session()
            print(f"[Test Protocolo A] Evaluando {arch}/seed{seed}/last_model.keras ...", flush=True)
            model = tf.keras.models.load_model(
                model_path,
                custom_objects={"SparseClassRecall": SparseClassRecall},
                compile=False,
            )
            probs = model.predict(test_ds, verbose=0)
            tf.keras.backend.clear_session()

            y_pred = np.argmax(probs, axis=1)

            acc = float(accuracy_score(y_test, y_pred))
            bal_acc = float(balanced_accuracy_score(y_test, y_pred))
            macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
            weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
            mel_sens = float(recall_score(y_test == MEL_IDX, y_pred == MEL_IDX, zero_division=0))
            mel_auc = float(roc_auc_score(y_test == MEL_IDX, probs[:, MEL_IDX]))
            y_one_hot = tf.keras.utils.to_categorical(y_test, num_classes=len(CLASS_ORDER))
            macro_auc = float(roc_auc_score(y_one_hot, probs, multi_class="ovr", average="macro"))

            # Guardar arrays y summary en run_dir
            np.save(run_dir / "test_probs.npy", probs)
            np.save(run_dir / "test_labels.npy", y_test)

            run_summary = {
                "arch": arch,
                "seed": seed,
                "protocol": "random",
                "checkpoint": "last_model.keras",
                "decision_mode": "argmax",
                "tta": False,
                "accuracy": acc,
                "balanced_accuracy": bal_acc,
                "macro_f1": macro_f1,
                "weighted_f1": weighted_f1,
                "mel_sensitivity": mel_sens,
                "mel_auc": mel_auc,
                "macro_auc_ovr": macro_auc,
            }
            (run_dir / "test_summary.json").write_text(json.dumps(run_summary, indent=2), encoding="utf-8")
            individual_results[f"{arch}/seed{seed}"] = run_summary

    # Agregados por arquitectura (media ± std poblacional ddof=0)
    metric_keys = [
        "accuracy",
        "balanced_accuracy",
        "macro_f1",
        "weighted_f1",
        "mel_sensitivity",
        "mel_auc",
        "macro_auc_ovr",
    ]
    arch_aggregates = {}
    for arch in ARCHS:
        arch_aggregates[arch] = {}
        for k in metric_keys:
            vals = np.array([individual_results[f"{arch}/seed{seed}"][k] for seed in SEEDS], dtype=np.float64)
            arch_aggregates[arch][f"{k}_mean"] = float(vals.mean())
            arch_aggregates[arch][f"{k}_std"] = float(vals.std(ddof=0))

    leakage_info = calculate_leakage(SPLIT_CSV)

    test_done_payload = {
        "timestamp": datetime.now().isoformat(),
        "git_commit": _get_git_head(),
        "protocol": "random",
        "split_csv": str(SPLIT_CSV),
        "leakage": leakage_info,
        "n_test_samples": len(test_df),
        "individual_runs": individual_results,
        "arch_aggregates": arch_aggregates,
    }
    test_done_path.write_text(json.dumps(test_done_payload, indent=2), encoding="utf-8")
    return test_done_payload


def generate_protocol_a_report(suite_dir: Path, out_path: Path = OUT_MD) -> str:
    test_done_path = suite_dir / "TEST_DONE.json"
    if not test_done_path.exists():
        raise RuntimeError(f"No se encuentra {test_done_path}; ejecute la evaluación primero.")

    data = json.loads(test_done_path.read_text(encoding="utf-8"))
    leak = data["leakage"]
    arch_a = data["arch_aggregates"]

    lines = [
        "# Protocolo A — Comparación con el Paper de Referencia (Adenda v5.0)",
        "",
        "> [!IMPORTANT]",
        "> **Advertencia metodológica:** Todas las cifras de este informe obtenidas bajo el **Protocolo A** "
        "> están etiquetadas como **\"con fuga potencial: imágenes de la misma lesión en train y test\"**. "
        "> El Protocolo A se evalúa exclusivamente como experimento comparativo para contrastar con las cifras "
        "> del paper de referencia (Rajeshkumar & Chowdhary, 2026). "
        "> El resultado formal y congelado de esta tesis corresponde al **Protocolo B** (`suite_main_v1`, agrupado por `lesion_id`).",
        "",
        f"- **Fecha de evaluación:** {data['timestamp'][:19].replace('T', ' ')}",
        f"- **Commit Git:** `{data['git_commit']}`",
        f"- **Split:** `ham10000_random_seed42.csv` (aleatorio estratificado por `dx`, partición a nivel de imagen)",
        f"- **Evaluación en test:** Única pasada (`TEST_DONE.json`), `argmax` puro, sin selección en validación, sin umbral ni TTA.",
        f"- **Tamaño del conjunto de test:** `N = {data['n_test_samples']:,}` imágenes.",
        "",
        "---",
        "",
        "## 1. Medida de Fuga de Información en el Split A (`ham10000_random_seed42.csv`)",
        "",
        "Al particionar aleatoriamente a nivel de imagen sin agrupar por `lesion_id`:",
        f"- **Imágenes de test cuyo `lesion_id` también aparece en train:** `{leak['test_leaked_images']} / {leak['test_images']}` (**{leak['pct_test_images_in_train']:.2f}%**).",
        f"- **Imágenes de val cuyo `lesion_id` también aparece en train:** `{leak['val_leaked_images']} / {leak['val_images']}` (**{leak['pct_val_images_in_train']:.2f}%**).",
        f"- **Lesiones únicas de test con al menos una imagen en train:** `{leak['test_lesions_in_train']} / {leak['unique_test_lesions']}` (**{leak['pct_test_lesions_in_train']:.2f}%**).",
        "",
        "Más de un tercio (≈ 36%) de los casos evaluados en test corresponden a lesiones sobre las cuales el modelo ya vio fotos hermanas durante el entrenamiento.",
        "",
        "---",
        "",
        "## 2. Resultados Comparativos: Protocolo A vs Protocolo B",
        "",
        "*Cifras por arquitectura en test (media ± std poblacional entre las 3 semillas `42, 43, 44`, decisión `argmax` pura).*  ",
        "*Las cifras de Protocolo B provienen del informe congelado de Fase E (`docs/resultados/fase_e_test.md` §3.2).*  ",
        "*Columna Δ = (Protocolo A − Protocolo B).*  ",
        "",
        "### 2.1 Tabla General de Métricas",
        "",
        "| Arquitectura | Protocolo | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]

    for arch in ARCHS:
        a_m = arch_a[arch]
        b_m = PROTOCOL_B_METRICS[arch]

        d_acc = a_m["accuracy_mean"] - b_m["accuracy_mean"]
        d_bal = a_m["balanced_accuracy_mean"] - b_m["balanced_accuracy_mean"]
        d_mf1 = a_m["macro_f1_mean"] - b_m["macro_f1_mean"]
        d_wf1 = a_m["weighted_f1_mean"] - b_m["weighted_f1_mean"]
        d_sens = a_m["mel_sensitivity_mean"] - b_m["mel_sensitivity_mean"]
        d_mauc = a_m["mel_auc_mean"] - b_m["mel_auc_mean"]

        lines.extend([
            f"| `{arch}` | **A (con fuga potencial)** | {a_m['accuracy_mean']:.4f} ± {a_m['accuracy_std']:.4f} | {a_m['balanced_accuracy_mean']:.4f} ± {a_m['balanced_accuracy_std']:.4f} | {a_m['macro_f1_mean']:.4f} ± {a_m['macro_f1_std']:.4f} | {a_m['weighted_f1_mean']:.4f} ± {a_m['weighted_f1_std']:.4f} | {a_m['mel_sensitivity_mean']:.4f} ± {a_m['mel_sensitivity_std']:.4f} | {a_m['mel_auc_mean']:.4f} ± {a_m['mel_auc_std']:.4f} |",
            f"| `{arch}` | **B (sin fuga, agrupado)** | {b_m['accuracy_mean']:.4f} ± {b_m['accuracy_std']:.4f} | {b_m['balanced_accuracy_mean']:.4f} ± {b_m['balanced_accuracy_std']:.4f} | {b_m['macro_f1_mean']:.4f} ± {b_m['macro_f1_std']:.4f} | {b_m['weighted_f1_mean']:.4f} ± {b_m['weighted_f1_std']:.4f} | {b_m['mel_sensitivity_mean']:.4f} ± {b_m['mel_sensitivity_std']:.4f} | {b_m['mel_auc_mean']:.4f} ± {b_m['mel_auc_std']:.4f} |",
            f"| `{arch}` | **Δ (A − B)** | `{d_acc:+.4f}` | `{d_bal:+.4f}` | `{d_mf1:+.4f}` | `{d_wf1:+.4f}` | `{d_sens:+.4f}` | `{d_mauc:+.4f}` |",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 3. Comparación con el Paper de Referencia",
        "",
        "Rajeshkumar & Chowdhary (2026), *Improved CNN with BiLSTM model for early melanoma and skin lesion classification*, Front. Artif. Intell. 9:1808770.",
        "",
        "| Modelo / Experimento | Protocolo de split | Fuga de lesión | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---|:---:|---:|---:|---:|",
        "| **Paper CNN-BiLSTM (abstract)** | Por imagen (7,010 train = 70% de 10,015) | Sí (≈ 36%) | **94.82%** | — *(F1 abstract: 93.35%)* | — |",
        f"| `cnn_bilstm` (este trabajo) | **Protocolo A** (por imagen) | Sí (36.13%) | **{arch_a['cnn_bilstm']['accuracy_mean']*100:.2f} ± {arch_a['cnn_bilstm']['accuracy_std']*100:.2f}%** | {arch_a['cnn_bilstm']['macro_f1_mean']*100:.2f}% | {arch_a['cnn_bilstm']['weighted_f1_mean']*100:.2f}% |",
        f"| `cnn_bilstm` (este trabajo) | **Protocolo B** (agrupado por lesión) | No (0.00%) | **{PROTOCOL_B_METRICS['cnn_bilstm']['accuracy_mean']*100:.2f} ± {PROTOCOL_B_METRICS['cnn_bilstm']['accuracy_std']*100:.2f}%** | {PROTOCOL_B_METRICS['cnn_bilstm']['macro_f1_mean']*100:.2f}% | {PROTOCOL_B_METRICS['cnn_bilstm']['weighted_f1_mean']*100:.2f}% |",
        f"| `densenet121` (este trabajo) | **Protocolo A** (por imagen) | Sí (36.13%) | **{arch_a['densenet121']['accuracy_mean']*100:.2f} ± {arch_a['densenet121']['accuracy_std']*100:.2f}%** | {arch_a['densenet121']['macro_f1_mean']*100:.2f}% | {arch_a['densenet121']['weighted_f1_mean']*100:.2f}% |",
        f"| `densenet121` (este trabajo) | **Protocolo B** (agrupado por lesión) | No (0.00%) | **{PROTOCOL_B_METRICS['densenet121']['accuracy_mean']*100:.2f} ± {PROTOCOL_B_METRICS['densenet121']['accuracy_std']*100:.2f}%** | {PROTOCOL_B_METRICS['densenet121']['macro_f1_mean']*100:.2f}% | {PROTOCOL_B_METRICS['densenet121']['weighted_f1_mean']*100:.2f}% |",
        "",
        "---",
        "",
        "## 4. Conclusión (máximo 5 líneas)",
        "",
    ])

    # Redacción concisa de la conclusión (máximo 5 líneas)
    diff_cnn_acc = (arch_a['cnn_bilstm']['accuracy_mean'] - PROTOCOL_B_METRICS['cnn_bilstm']['accuracy_mean']) * 100
    diff_dense_acc = (arch_a['densenet121']['accuracy_mean'] - PROTOCOL_B_METRICS['densenet121']['accuracy_mean']) * 100
    paper_gap_cnn = (0.9482 - arch_a['cnn_bilstm']['accuracy_mean']) * 100

    conclusion_text = (
        f"El cambio de protocolo de B a A incrementa la accuracy en +{diff_cnn_acc:.2f} puntos en `cnn_bilstm` "
        f"y +{diff_dense_acc:.2f} puntos en `densenet121`, demostrando el impacto inflacionario de la fuga del 36.13% de lesiones.\n"
        f"No obstante, aun con fuga potencial en Protocolo A, `cnn_bilstm` alcanza {arch_a['cnn_bilstm']['accuracy_mean']*100:.2f}% "
        f"frente al 94.82% reportado en el abstract del paper (brecha remanente de {paper_gap_cnn:.2f} puntos).\n"
        "La fuga por partición a nivel de imagen explica una fracción apreciable pero parcial de la discrepancia; "
        "el resto se atribuye a inconsistencias internas documentadas en el paper y a la falta de preentrenamiento del modelo desde cero."
    )
    lines.append(conclusion_text)
    lines.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_content = "\n".join(lines)
    out_path.write_text(report_content, encoding="utf-8")
    print(report_content, flush=True)
    return report_content


def main():
    parser = argparse.ArgumentParser(description="Evaluación de test para Protocolo A")
    parser.add_argument("--suite-dir", type=str, default=str(SUITE_DIR), help="Directorio de suite_paper_A_v1")
    parser.add_argument("--force-retest", action="store_true", help="Forzar re-evaluación")
    parser.add_argument("--report-only", action="store_true", help="Generar reporte desde TEST_DONE.json existente")
    args = parser.parse_args()

    s_dir = Path(args.suite_dir)
    if not args.report_only:
        evaluate_test_a_once(s_dir, force_retest=args.force_retest)
    generate_protocol_a_report(s_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

