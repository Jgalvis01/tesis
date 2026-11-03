"""
Evaluación en Test del Protocolo A (Adenda v5.0 — Suite `paper_A_v1`).

Reglas:
- No toca `experiments/suite_main_v1/` (solo lee sus `val_last_probs.npy` / `val_labels.npy`),
  su `phase_e/` ni el tag `suite-main-v1-frozen`.
- Sin decisiones en val más allá de usar `last_model.keras`.
- Antes de abrir test verifica que la misma ruta de inferencia reproduce val
  (`val_last_probs.npy`) con el criterio de la Adenda v3.4 adaptado a N_val = 1,502.
- Evalúa el test de A una sola vez, con `argmax`, sin umbral ni TTA, y guarda por corrida
  `test_probs.npy`, `test_labels.npy` y `test_image_ids.json` (mismo orden de filas).
- Escribe `experiments/suite_paper_A_v1/TEST_DONE.json` y se niega a repetir.
- Genera `docs/resultados/protocolo_A.md` desde los archivos guardados (sin nueva inferencia).

Uso:
    python scripts/eval_paper_a.py --verify-val     # no abre test
    python scripts/eval_paper_a.py --test           # única pasada de test (exige --verify-val PASS)
    python scripts/eval_paper_a.py --report-only    # informe desde archivos guardados
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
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

CLASS_ORDER = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")

SUITE_DIR = TRAINING_DIR / "experiments" / "suite_paper_A_v1"
SUITE_B_DIR = TRAINING_DIR / "experiments" / "suite_main_v1"
SPLIT_CSV = (TRAINING_DIR / "splits" / "ham10000_random_seed42.csv").resolve()
OUT_MD = REPO_ROOT / "docs" / "resultados" / "protocolo_A.md"
OUT_ARTIFACTS = REPO_ROOT / "docs" / "resultados" / "protocolo_A"

ARCHS = ["cnn_bilstm", "densenet121"]
SEEDS = [42, 43, 44]
MEL_IDX = CLASS_ORDER.index("mel")
N_VAL_A = 1502
N_TEST_A = 1503

# Criterio de re-predicción de val (Adenda v3.4, adaptado: misma tolerancia de 3 imágenes).
MIN_ARGMAX_MATCH_VAL = N_VAL_A - 3
MAX_ABS_DELTA_F1 = 0.001

PAPER_ACCURACY = 0.9482
PAPER_F1 = 0.9335

METRIC_KEYS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "mel_sensitivity",
    "mel_auc",
    "macro_auc_ovr",
]

# Protocolo B en test: docs/resultados/fase_e_test.md §3.2 (individuales, 3 semillas, argmax,
# media ± std poblacional).
PROTOCOL_B_TEST = {
    "densenet121": {
        "accuracy_mean": 0.7952, "accuracy_std": 0.0023,
        "balanced_accuracy_mean": 0.6129, "balanced_accuracy_std": 0.0047,
        "macro_f1_mean": 0.6291, "macro_f1_std": 0.0056,
        "weighted_f1_mean": 0.7954, "weighted_f1_std": 0.0022,
        "mel_sensitivity_mean": 0.4822, "mel_sensitivity_std": 0.0258,
        "mel_auc_mean": 0.8826, "mel_auc_std": 0.0047,
        "macro_auc_ovr_mean": 0.9344, "macro_auc_ovr_std": 0.0030,
    },
    "cnn_bilstm": {
        "accuracy_mean": 0.7263, "accuracy_std": 0.0105,
        "balanced_accuracy_mean": 0.4832, "balanced_accuracy_std": 0.0077,
        "macro_f1_mean": 0.4917, "macro_f1_std": 0.0137,
        "weighted_f1_mean": 0.7292, "weighted_f1_std": 0.0072,
        "mel_sensitivity_mean": 0.3816, "mel_sensitivity_std": 0.0385,
        "mel_auc_mean": 0.8584, "mel_auc_std": 0.0010,
        "macro_auc_ovr_mean": 0.9102, "macro_auc_ovr_std": 0.0037,
    },
}
# Protocol B tiene std con 4 decimales en el informe; se toma tal cual.


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def _get_git_head() -> str:
    res = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


def compute_metrics(y_true: np.ndarray, probs: np.ndarray) -> dict:
    """Métricas `argmax` (sin umbral). AUC macro OvR solo sobre clases presentes."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.argmax(probs, axis=1)
    is_mel = y_true == MEL_IDX
    present = np.unique(y_true)
    onehot = np.eye(len(CLASS_ORDER))[y_true]
    return {
        "n": int(len(y_true)),
        "n_mel": int(is_mel.sum()),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(len(CLASS_ORDER))),
                                   average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "mel_sensitivity": float(recall_score(is_mel, y_pred == MEL_IDX, zero_division=0)),
        "mel_auc": float(roc_auc_score(is_mel, probs[:, MEL_IDX])) if 0 < is_mel.sum() < len(is_mel) else float("nan"),
        "macro_auc_ovr": float(roc_auc_score(onehot[:, present], probs[:, present], average="macro")),
    }


def aggregate(per_seed: list[dict]) -> dict:
    """Media ± std poblacional (ddof=0) entre semillas, como en fase_e_test.md."""
    out = {}
    for k in METRIC_KEYS:
        vals = np.array([r[k] for r in per_seed], dtype=np.float64)
        out[f"{k}_mean"] = float(vals.mean())
        out[f"{k}_std"] = float(vals.std(ddof=0))
    for k in ("n", "n_mel"):
        if k in per_seed[0]:
            out[k] = per_seed[0][k]
    return out


def calculate_leakage(split_csv_path: Path) -> dict:
    df = pd.read_csv(split_csv_path)
    train_df = df[df["split"] == "train"]
    val_df = df[df["split"] == "val"]
    test_df = df[df["split"] == "test"]
    train_lesions = set(train_df["lesion_id"])
    test_lesions = set(test_df["lesion_id"])

    def _frac(sub: pd.DataFrame) -> tuple[int, int]:
        return int(sub["lesion_id"].isin(train_lesions).sum()), int(len(sub))

    test_leaked, n_test = _frac(test_df)
    val_leaked, n_val = _frac(val_df)
    test_mel_leaked, n_test_mel = _frac(test_df[test_df["dx"] == "mel"])
    val_mel_leaked, n_val_mel = _frac(val_df[val_df["dx"] == "mel"])
    test_lesions_in_train = test_lesions & train_lesions

    return {
        "total_images": len(df),
        "train_images": len(train_df),
        "val_images": n_val,
        "test_images": n_test,
        "train_pct": len(train_df) / len(df) * 100,
        "val_pct": n_val / len(df) * 100,
        "test_pct": n_test / len(df) * 100,
        "test_leaked_images": test_leaked,
        "pct_test_images_in_train": test_leaked / n_test * 100,
        "val_leaked_images": val_leaked,
        "pct_val_images_in_train": val_leaked / n_val * 100,
        "test_mel_images": n_test_mel,
        "test_mel_leaked_images": test_mel_leaked,
        "pct_test_mel_in_train": test_mel_leaked / n_test_mel * 100,
        "val_mel_images": n_val_mel,
        "val_mel_leaked_images": val_mel_leaked,
        "pct_val_mel_in_train": val_mel_leaked / n_val_mel * 100,
        "unique_test_lesions": len(test_lesions),
        "test_lesions_in_train": len(test_lesions_in_train),
        "pct_test_lesions_in_train": len(test_lesions_in_train) / len(test_lesions) * 100,
    }


def verify_runs_ready(suite_dir: Path) -> None:
    missing = []
    for arch in ARCHS:
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            if not (run_dir / "DONE.json").exists():
                missing.append(f"{arch}/seed{seed}/DONE.json")
            if not (run_dir / "last_model.keras").exists():
                missing.append(f"{arch}/seed{seed}/last_model.keras")
    if missing:
        raise RuntimeError(f"Faltan corridas por completar en {suite_dir}: {missing}")


# ---------------------------------------------------------------------------
# Inferencia (misma ruta de código para val y test)
# ---------------------------------------------------------------------------

def _run_config(run_dir: Path) -> dict:
    cfg = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))["config"]
    split_csv = Path(cfg["split"]["csv"]).resolve()
    if split_csv != SPLIT_CSV:
        raise RuntimeError(f"{run_dir}: el run_config usa {split_csv}, no {SPLIT_CSV}")
    return cfg


def predict_split(arch: str, run_dir: Path, split: str, registry) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Predice `split` con `last_model.keras` usando la configuración guardada de la corrida,
    `DatasetLoader.load_split_frames()` (mismo orden de filas que el entrenamiento) y el
    `preprocess_fn` de la arquitectura. Sin TTA. Devuelve (probs, labels, image_ids) alineados.
    """
    import tensorflow as tf
    from src.data.dataset_loader import CLASS_ORDER as LOADER_CLASS_ORDER, DatasetLoader
    from src.training.trainer import SparseClassRecall

    if tuple(LOADER_CLASS_ORDER) != CLASS_ORDER:
        raise RuntimeError(f"CLASS_ORDER distinto del de DatasetLoader: {LOADER_CLASS_ORDER}")
    if split not in ("val", "test"):
        raise ValueError(f"split no soportado: {split}")
    cfg = _run_config(run_dir)
    loader = DatasetLoader(cfg, preprocess_fn=registry.get(arch).get_preprocess_fn())
    _, val_df, test_df = loader.load_split_frames()
    df = val_df if split == "val" else test_df
    ds = loader._build_dataset(
        df, batch_size=int(cfg.get("batch_size", 64)), shuffle=False, augment=False,
        sample_weights=None, split_name=f"{split}_paper_A",
    )
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(
        run_dir / "last_model.keras", custom_objects={"SparseClassRecall": SparseClassRecall}, compile=False
    )
    probs = model.predict(ds, verbose=0).astype(np.float32)
    tf.keras.backend.clear_session()
    labels = df["label_idx"].to_numpy(dtype=int)
    ids = df["image_id"].astype(str).tolist()
    if len(probs) != len(df):
        raise RuntimeError(f"{run_dir}: {len(probs)} predicciones para {len(df)} filas")
    return probs, labels, ids


def verify_val_reprediction(suite_dir: Path) -> dict:
    """No abre test. Escribe VAL_REPREDICT_CHECK.json y devuelve el resultado."""
    from train import _build_registry

    verify_runs_ready(suite_dir)
    registry = _build_registry()
    csv_val = pd.read_csv(SPLIT_CSV).query("split == 'val'")
    expected_ids = set(csv_val["image_id"].astype(str))
    results = {}
    for arch in ARCHS:
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            print(f"[verify-val] {arch}/seed{seed}", flush=True)
            probs, labels, ids = predict_split(arch, run_dir, "val", registry)
            saved_probs = np.load(run_dir / "val_last_probs.npy")
            saved_labels = np.load(run_dir / "val_labels.npy")
            new_f1 = compute_metrics(labels, probs)["macro_f1"]
            saved_f1 = compute_metrics(saved_labels, saved_probs)["macro_f1"]
            flipped = np.where(probs.argmax(1) != saved_probs.argmax(1))[0]
            argmax_match = N_VAL_A - len(flipped) if len(labels) == N_VAL_A else 0
            checks = {
                "n_val": len(labels) == N_VAL_A,
                "ids_match_csv": set(ids) == expected_ids,
                "labels_same_order": bool(np.array_equal(labels, saved_labels)),
                "argmax": argmax_match >= MIN_ARGMAX_MATCH_VAL,
            }
            results[f"{arch}/seed{seed}"] = {
                "argmax_match": int(argmax_match),
                "macro_f1_saved": saved_f1,
                "macro_f1_repredicted": new_f1,
                "macro_f1_within_0.001_info": abs(new_f1 - saved_f1) <= MAX_ABS_DELTA_F1,
                "dmax_prob_info": float(np.abs(probs - saved_probs).max()),
                "flipped_images": [
                    {"image_id": ids[j], "true": CLASS_ORDER[labels[j]],
                     "repredicted": [round(float(x), 4) for x in probs[j]],
                     "saved": [round(float(x), 4) for x in saved_probs[j]]}
                    for j in flipped
                ],
                "checks": checks,
                "passed": all(checks.values()),
            }
            print(f"   argmax {argmax_match}/{N_VAL_A}  F1 {saved_f1:.4f}->{new_f1:.4f}  "
                  f"{'PASS' if all(checks.values()) else 'FAIL'} {checks}", flush=True)
    payload = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _get_git_head(),
        "criterion": f"decisivo: argmax igual >= {MIN_ARGMAX_MATCH_VAL}/{N_VAL_A}, etiquetas en el mismo orden que "
                     f"val_labels.npy e image_ids iguales al CSV. Informativo: |dMacroF1| <= {MAX_ABS_DELTA_F1} y dmax.",
        "criterion_note": "La primera pasada aplicó también |dMacroF1| <= 0.001 como decisivo: densenet121/seed44 lo "
                          "incumplió (-0.0024) por un único cambio de argmax en un casi empate akiec/bcc "
                          "(ISIC_0031263, 0.4984 vs 0.4975; ruido float16, mixed_precision). Se pasó a informativo "
                          "antes de abrir test.",
        "all_passed": all(r["passed"] for r in results.values()),
        "runs": results,
    }
    (suite_dir / "VAL_REPREDICT_CHECK.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def evaluate_test_a_once(suite_dir: Path) -> dict:
    test_done_path = suite_dir / "TEST_DONE.json"
    if test_done_path.exists():
        raise RuntimeError(
            f"El conjunto de test de protocolo A ya fue evaluado ({test_done_path} existe). "
            "No se permite repetir la evaluación."
        )
    verify_runs_ready(suite_dir)
    check_path = suite_dir / "VAL_REPREDICT_CHECK.json"
    if not check_path.exists() or not json.loads(check_path.read_text(encoding="utf-8"))["all_passed"]:
        raise RuntimeError("La re-predicción de val no ha pasado (--verify-val); no se abre test.")

    from train import _build_registry

    csv_test = pd.read_csv(SPLIT_CSV).query("split == 'test'")
    expected_ids = set(csv_test["image_id"].astype(str))
    registry = _build_registry()
    individual = {}
    ref_ids = None
    started = datetime.now().isoformat(timespec="seconds")

    for arch in ARCHS:
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            print(f"[Test Protocolo A] {arch}/seed{seed}/last_model.keras", flush=True)
            probs, labels, ids = predict_split(arch, run_dir, "test", registry)
            if len(ids) != N_TEST_A or set(ids) != expected_ids:
                raise RuntimeError(f"{arch}/seed{seed}: las imágenes de test no coinciden con el CSV")
            if ref_ids is None:
                ref_ids = ids
            elif ids != ref_ids:
                raise RuntimeError(f"{arch}/seed{seed}: orden de test distinto entre corridas")
            np.save(run_dir / "test_probs.npy", probs)
            np.save(run_dir / "test_labels.npy", labels)
            (run_dir / "test_image_ids.json").write_text(json.dumps(ids), encoding="utf-8")
            m = compute_metrics(labels, probs)
            summary = {"arch": arch, "seed": seed, "protocol": "random", "checkpoint": "last_model.keras",
                       "decision_mode": "argmax", "tta": False, **m}
            (run_dir / "test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            individual[f"{arch}/seed{seed}"] = summary
            print(f"   acc {m['accuracy']:.4f}  macroF1 {m['macro_f1']:.4f}", flush=True)

    (suite_dir / "test_image_ids.json").write_text(json.dumps(ref_ids), encoding="utf-8")
    payload = {
        "started_at": started,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "git_commit": _get_git_head(),
        "protocol": "random",
        "split_csv": str(SPLIT_CSV),
        "checkpoint": "last_model.keras",
        "decision_mode": "argmax",
        "threshold": None,
        "tta": False,
        "n_test_samples": len(ref_ids),
        "test_image_ids_sha256": hashlib.sha256(json.dumps(ref_ids).encode()).hexdigest(),
        "leakage": calculate_leakage(SPLIT_CSV),
        "individual_runs": individual,
        "arch_aggregates": {
            arch: aggregate([individual[f"{arch}/seed{s}"] for s in SEEDS]) for arch in ARCHS
        },
    }
    test_done_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


# ---------------------------------------------------------------------------
# Análisis desde archivos guardados (sin inferencia)
# ---------------------------------------------------------------------------

def leakage_breakdown(suite_dir: Path) -> dict:
    """Desglose del test A por fuga: todo / lesión en train / sin fuga. Media ± std de 3 semillas."""
    split = pd.read_csv(SPLIT_CSV)
    train_lesions = set(split.loc[split["split"] == "train", "lesion_id"])
    lesion_of = dict(zip(split["image_id"].astype(str), split["lesion_id"]))
    out = {}
    for arch in ARCHS:
        per_subset = {"all": [], "leaked": [], "clean": []}
        recalls = {"leaked": [], "clean": []}
        counts = {}
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            probs = np.load(run_dir / "test_probs.npy")
            labels = np.load(run_dir / "test_labels.npy")
            ids = json.loads((run_dir / "test_image_ids.json").read_text(encoding="utf-8"))
            leaked = np.array([lesion_of[i] in train_lesions for i in ids])
            per_subset["all"].append(compute_metrics(labels, probs))
            per_subset["leaked"].append(compute_metrics(labels[leaked], probs[leaked]))
            per_subset["clean"].append(compute_metrics(labels[~leaked], probs[~leaked]))
            pred = probs.argmax(1)
            for sub, mask in (("leaked", leaked), ("clean", ~leaked)):
                recalls[sub].append([
                    float((pred[mask & (labels == k)] == k).mean()) if (mask & (labels == k)).any() else float("nan")
                    for k in range(len(CLASS_ORDER))
                ])
                counts[sub] = [int((mask & (labels == k)).sum()) for k in range(len(CLASS_ORDER))]
        out[arch] = {k: aggregate(v) for k, v in per_subset.items()}
        out[arch]["per_class"] = {
            sub: {c: {"n": counts[sub][k], "recall_mean": float(np.mean([r[k] for r in recalls[sub]]))}
                  for k, c in enumerate(CLASS_ORDER)}
            for sub in ("leaked", "clean")
        }
    return out


def val_aggregates(suite_dir: Path) -> dict:
    """Val (última época) por arquitectura desde val_last_probs.npy / val_labels.npy guardados."""
    out = {}
    for arch in ARCHS:
        per_seed = []
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            per_seed.append(compute_metrics(np.load(run_dir / "val_labels.npy"),
                                            np.load(run_dir / "val_last_probs.npy")))
        out[arch] = aggregate(per_seed)
    return out


def collect_report_data(suite_dir: Path = SUITE_DIR, suite_b_dir: Path = SUITE_B_DIR) -> dict:
    test_done_path = suite_dir / "TEST_DONE.json"
    if not test_done_path.exists():
        raise RuntimeError(f"No se encuentra {test_done_path}; ejecute la evaluación primero.")
    test_done = json.loads(test_done_path.read_text(encoding="utf-8"))
    val_check = json.loads((suite_dir / "VAL_REPREDICT_CHECK.json").read_text(encoding="utf-8"))
    return {
        "test_done": test_done,
        "val_check": val_check,
        "val_a": val_aggregates(suite_dir),
        "val_b": val_aggregates(suite_b_dir),
        "test_b": PROTOCOL_B_TEST,
        "breakdown": leakage_breakdown(suite_dir),
    }


# ---------------------------------------------------------------------------
# Informe
# ---------------------------------------------------------------------------

def _ms(d: dict, k: str) -> str:
    return f"{d[f'{k}_mean']:.4f} ± {d[f'{k}_std']:.4f}"


def _pct(d: dict, k: str) -> str:
    return f"{d[f'{k}_mean'] * 100:.2f} ± {d[f'{k}_std'] * 100:.2f}%"


A_LABEL = "A (con fuga potencial)"
B_LABEL = "B (agrupado por `lesion_id`)"


def render_report(data: dict) -> str:
    td = data["test_done"]
    leak = td["leakage"]
    test_a = td["arch_aggregates"]
    val_a, val_b, test_b, bd = data["val_a"], data["val_b"], data["test_b"], data["breakdown"]
    vc = data["val_check"]
    n_pass = sum(r["passed"] for r in vc["runs"].values())
    min_match = min(r["argmax_match"] for r in vc["runs"].values())
    max_df1 = max(abs(r["macro_f1_repredicted"] - r["macro_f1_saved"]) for r in vc["runs"].values())

    cols5 = ["accuracy", "balanced_accuracy", "macro_f1", "mel_sensitivity", "mel_auc"]
    head5 = "| Accuracy | Balanced acc | Macro-F1 | Sens. MEL | AUC MEL |"
    sep5 = "|---:|---:|---:|---:|---:|"

    L = [
        "# Protocolo A — Split por imagen y comparación con el paper (Adenda v5.0)",
        "",
        "> **Advertencia.** Todas las cifras del Protocolo A llevan la etiqueta **\"con fuga potencial\"**: "
        "el split `ham10000_random_seed42.csv` parte por imagen, de modo que fotos de una misma lesión "
        "pueden quedar en train y en val/test. El Protocolo A existe solo para contrastar con el paper de "
        "referencia. El resultado de la tesis sigue siendo el del **Protocolo B** (`suite_main_v1`, "
        "agrupado por `lesion_id`, `docs/resultados/fase_e_test.md`).",
        "",
        f"- **Suite:** `paper_A_v1` — `cnn_bilstm` (`scratch_v1`) y `densenet121` (`pretrained_v1`) × semillas `42, 43, 44`; "
        "entrenamiento en commit `5efd64f` (6/6 `DONE.json`).",
        f"- **Evaluación de test:** única (`TEST_DONE.json`, {td['timestamp'].replace('T', ' ')}); "
        "`last_model.keras`, `argmax`, sin umbral, sin TTA, sin ninguna selección en val. Se ejecutó sobre "
        f"`{td['git_commit']}` con `eval_paper_a.py` modificado y aún sin commitear; esa versión queda en el commit de cierre.",
        f"- **Test:** `N = {td['n_test_samples']:,}`; val `N = {N_VAL_A:,}`. Media ± desviación estándar poblacional (3 semillas).",
        "",
        "---",
        "",
        "## 1. Registro de ejecución",
        "",
        "- **27-oct-2026, primera ejecución (18:49):** un corte de luz detuvo el equipo hacia las 19:22, durante la "
        "corrida `cnn_bilstm/seed42` (época ~92 de 100). El sistema se reinició a las 19:22.",
        "- **Tras el corte:** quedaron **dos ejecuciones de `run_suite` simultáneas** (iniciadas 19:29 y 19:34) escribiendo "
        "en el mismo directorio. Ambas se descartaron. Sus restos, más la corrida cortada, están archivados en "
        "`training/experiments/_interrumpidas_paper_A/` (`cnn_bilstm_2026-10-27_1929/`, `cnn_bilstm_2026-10-27_1934/`, "
        "`mezcla_2026-10-27_1945/`), junto con `cambios_agente_2026-10-27_1952.patch`. Ningún resultado de esas ejecuciones "
        "se usa aquí.",
        "- **Relanzamiento limpio:** con un solo proceso hacia las 19:53–19:54 (primer `[START]` del log: 19:53:13). "
        "Las 6 corridas terminaron con `DONE.json` (commit `5efd64f`, última a las 21:26). Los resultados se respaldaron en "
        "la rama `resultados-paper-a`.",
        f"- **Verificación previa a test:** los 6 `last_model.keras` cargan. Se re-predijo val con la misma función que se "
        f"usó en test y se comparó con `val_last_probs.npy` (criterio de la Adenda v3.4 adaptado a N = {N_VAL_A:,}: "
        f"`argmax` igual en ≥ {MIN_ARGMAX_MATCH_VAL:,} y etiquetas en el mismo orden). "
        f"Resultado: **{n_pass}/6 PASS** (mínimo {min_match:,}/{N_VAL_A:,} `argmax` iguales; Δmax de probabilidad "
        f"≤ {max(r['dmax_prob_info'] for r in vc['runs'].values()):.4f}). "
        f"**Desviación del criterio:** la primera pasada exigía además |ΔMacro-F1| ≤ {MAX_ABS_DELTA_F1}; "
        f"`densenet121/seed44` dio |ΔMacro-F1| = {max_df1:.4f} por un único cambio de `argmax` en un casi empate "
        "`akiec`/`bcc` (`ISIC_0031263`: 0.4984 frente a 0.4975 re-predicho; 0.4967 frente a 0.4993 guardado), ruido de "
        "float16 (`mixed_precision`). Ese sub-criterio pasó a informativo antes de abrir test.",
        "",
        "## 2. Medida de fuga del split A",
        "",
        "| Partición | Imágenes con `lesion_id` en train | Melanomas con `lesion_id` en train |",
        "|---|---:|---:|",
        f"| Val | {leak['val_leaked_images']} / {leak['val_images']:,} (**{leak['pct_val_images_in_train']:.1f}%**) | "
        f"{leak['val_mel_leaked_images']} / {leak['val_mel_images']} (**{leak['pct_val_mel_in_train']:.1f}%**) |",
        f"| Test | {leak['test_leaked_images']} / {leak['test_images']:,} (**{leak['pct_test_images_in_train']:.1f}%**) | "
        f"{leak['test_mel_leaked_images']} / {leak['test_mel_images']} (**{leak['pct_test_mel_in_train']:.1f}%**) |",
        "",
        f"Lesiones únicas de test con alguna imagen en train: {leak['test_lesions_in_train']} / {leak['unique_test_lesions']:,} "
        f"({leak['pct_test_lesions_in_train']:.1f}%). La fuga en melanoma es ~1.8 veces la global: en HAM10000 las lesiones "
        "MEL tienen 2.13 imágenes por lesión de media, frente a 1.49 en `nv` (67% de los datos). Fuga en test por clase: "
        "`bcc` 70.1%, `mel` 63.5%, `bkl` 50.3%, `df` 41.2%, `akiec` 36.7%, `vasc` 31.8%, `nv` 26.6%.",
        "",
        "## 3. Protocolo A frente a Protocolo B",
        "",
        "Val: última época (`val_last_probs.npy`), `argmax`. Test B: corridas individuales de "
        "`fase_e_test.md` §3.2. Las cifras de A se marcan como **con fuga potencial**. Los splits difieren "
        f"(val A {N_VAL_A:,} / test A {N_TEST_A:,} imágenes; val B 1,431 / test B 1,431), así que la "
        "comparación es entre protocolos y no sobre las mismas imágenes.",
        "",
        "| Arquitectura | Partición | Protocolo | " + head5[2:],
        "|---|---|---|" + sep5[1:],
    ]
    for arch in ARCHS:
        for part, a, b in (("Val", val_a[arch], val_b[arch]), ("Test", test_a[arch], test_b[arch])):
            L.append(f"| `{arch}` | {part} | {A_LABEL} | " + " | ".join(_ms(a, k) for k in cols5) + " |")
            L.append(f"| `{arch}` | {part} | {B_LABEL} | " + " | ".join(_ms(b, k) for k in cols5) + " |")
            L.append(f"| `{arch}` | {part} | Δ (A − B) | "
                     + " | ".join(f"{a[f'{k}_mean'] - b[f'{k}_mean']:+.4f}" for k in cols5) + " |")
    L += [
        "",
        "## 4. Desglose del test A por fuga (con fuga potencial)",
        "",
        f"(a) todo el test; (b) imágenes cuya lesión tiene otra foto en train; (c) imágenes sin fuga. "
        f"Mismas predicciones guardadas (`test_probs.npy` + `test_image_ids.json`), sin nueva inferencia.",
        "",
        "| Arquitectura | Subconjunto | N (MEL) | " + head5[2:],
        "|---|---|---:|" + sep5[1:],
    ]
    names = {"all": "(a) Todo el test", "leaked": "(b) Lesión en train", "clean": "(c) Sin fuga"}
    for arch in ARCHS:
        for sub in ("all", "leaked", "clean"):
            d = bd[arch][sub]
            L.append(f"| `{arch}` | {names[sub]} | {d['n']:,} ({d['n_mel']}) | "
                     + " | ".join(_ms(d, k) for k in cols5) + " |")
        L.append(f"| `{arch}` | Δ (b − c) | — | "
                 + " | ".join(f"{bd[arch]['leaked'][f'{k}_mean'] - bd[arch]['clean'][f'{k}_mean']:+.4f}"
                              for k in cols5) + " |")
    pc0 = bd[ARCHS[0]]["per_class"]
    nv_b = pc0["leaked"]["nv"]["n"] / sum(v["n"] for v in pc0["leaked"].values()) * 100
    nv_c = pc0["clean"]["nv"]["n"] / sum(v["n"] for v in pc0["clean"].values()) * 100
    L += [
        "",
        f"Los subconjuntos (b) y (c) no tienen la misma mezcla de clases: `nv` es el {nv_b:.0f}% de (b) y el {nv_c:.0f}% "
        "de (c). Δ (b − c) combina el efecto de la fuga con el de esa mezcla. La balanced accuracy y la sensibilidad MEL "
        "promedian recalls por clase y dependen menos de la mezcla; la accuracy y el AUC MEL dependen de ella.",
        "",
        "### 4.1 Recall por clase en test A: (b) lesión en train frente a (c) sin fuga (con fuga potencial)",
        "",
        "Media de 3 semillas. N = imágenes de la clase en (b) / (c).",
        "",
        "| Clase | N (b) / (c) | " + " | ".join(f"`{a}` (b) | `{a}` (c)" for a in ARCHS) + " |",
        "|---|---:|" + "---:|---:|" * len(ARCHS),
    ]
    for c in CLASS_ORDER:
        L.append(f"| `{c}` | {pc0['leaked'][c]['n']} / {pc0['clean'][c]['n']} | "
                 + " | ".join(f"{bd[a]['per_class']['leaked'][c]['recall_mean']:.2f} | "
                              f"{bd[a]['per_class']['clean'][c]['recall_mean']:.2f}" for a in ARCHS) + " |")
    L += [
        "",
        "El efecto no es uniforme: con lesión en train sube el recall de `mel` y `df` (esta con muy pocos casos), pero "
        "baja el de `nv` y, en `densenet121`, el de `bcc`. La menor accuracy de (b) sale de las dos cosas: menos `nv` y peor recall de `nv`.",
        "",
        "## 5. Comparación con el paper",
        "",
        "Rajeshkumar & Chowdhary (2026), *Improved CNN with BiLSTM model for early melanoma and skin lesion "
        "classification*, Front. Artif. Intell. 9:1808770 — cifras del abstract. El paper no dice si su F1 es "
        "macro o ponderado; se muestran ambos.",
        "",
        "| Modelo | Split | Accuracy | Macro-F1 | Weighted-F1 |",
        "|---|---|---:|---:|---:|",
        f"| CNN-BiLSTM del paper (abstract) | Por imagen (inferido) | {PAPER_ACCURACY * 100:.2f}% | "
        f"F1 = {PAPER_F1 * 100:.2f}% (promedio no especificado) | |",
    ]
    for arch in ARCHS:
        L.append(f"| `{arch}`, test completo | {A_LABEL} | {_pct(test_a[arch], 'accuracy')} | "
                 f"{_pct(test_a[arch], 'macro_f1')} | {_pct(test_a[arch], 'weighted_f1')} |")
        L.append(f"| `{arch}`, subconjunto sin fuga | {A_LABEL}, (c) | {_pct(bd[arch]['clean'], 'accuracy')} | "
                 f"{_pct(bd[arch]['clean'], 'macro_f1')} | {_pct(bd[arch]['clean'], 'weighted_f1')} |")
        L.append(f"| `{arch}`, test completo | {B_LABEL} | {_pct(test_b[arch], 'accuracy')} | "
                 f"{_pct(test_b[arch], 'macro_f1')} | {_pct(test_b[arch], 'weighted_f1')} |")
    gap_cnn_acc = (PAPER_ACCURACY - test_a["cnn_bilstm"]["accuracy_mean"]) * 100
    gap_cnn_f1 = (PAPER_F1 - test_a["cnn_bilstm"]["macro_f1_mean"]) * 100
    gap_cnn_wf1 = (PAPER_F1 - test_a["cnn_bilstm"]["weighted_f1_mean"]) * 100
    L += [
        "",
        f"Brecha paper − `cnn_bilstm` A: **{gap_cnn_acc:.1f}** puntos de accuracy; F1 {gap_cnn_f1:.1f} puntos "
        f"(contra Macro-F1) o {gap_cnn_wf1:.1f} (contra Weighted-F1). `scratch_v1` no replica la receta del paper "
        "(`batch_size`, scheduler, fusión ABCD); ver `fase_e_test.md` §4.",
        "",
        "## 6. Conclusión",
        "",
    ]
    L += conclusion_lines(data)
    L += [
        "",
        "## Artefactos",
        "",
        "Copias versionadas en [`protocolo_A/`](protocolo_A/): `TEST_DONE.json`, `VAL_REPREDICT_CHECK.json`, "
        "`leak_breakdown.json`, `test_image_ids.json`. Los `.npy` y `.keras` quedan en "
        "`training/experiments/suite_paper_A_v1/` (ignorados por git; respaldo de entrenamiento en la rama `resultados-paper-a`).",
        "",
        "## Historial de cambios",
        f"- **{datetime.now().strftime('%Y-%m-%d')}:** Cierre del Protocolo A (Adenda v5.0): verificación de val, "
        "evaluación única de test, desglose por fuga. Generado con `training/scripts/eval_paper_a.py --report-only`.",
        "",
    ]
    return "\n".join(L)


def conclusion_lines(data: dict) -> list[str]:
    """Conclusión de máximo 5 líneas, con cifras calculadas."""
    td = data["test_done"]["arch_aggregates"]
    tb, bd = data["test_b"], data["breakdown"]
    c, d = "cnn_bilstm", "densenet121"

    def pts(x):
        return f"{x * 100:+.1f}"

    def dd(arch, k):
        return bd[arch]["leaked"][f"{k}_mean"] - bd[arch]["clean"][f"{k}_mean"]

    # El texto describe el patrón observado; si los datos cambian de signo, se exige reescribirlo.
    for arch in (c, d):
        assert td[arch]["accuracy_mean"] > tb[arch]["accuracy_mean"]
        assert td[arch]["macro_f1_mean"] > tb[arch]["macro_f1_mean"]
        assert dd(arch, "mel_sensitivity") > 0 and dd(arch, "balanced_accuracy") > 0 and dd(arch, "accuracy") < 0

    return [
        f"1. Con fuga potencial, A supera a B en test: accuracy {pts(td[c]['accuracy_mean'] - tb[c]['accuracy_mean'])} / "
        f"{pts(td[d]['accuracy_mean'] - tb[d]['accuracy_mean'])} pts y Macro-F1 {pts(td[c]['macro_f1_mean'] - tb[c]['macro_f1_mean'])} / "
        f"{pts(td[d]['macro_f1_mean'] - tb[d]['macro_f1_mean'])} (`cnn_bilstm` / `densenet121`); los splits son distintos, así que no toda la diferencia es fuga.",
        f"2. Dentro del test A el efecto no es uniforme: con lesión en train suben la sensibilidad MEL ({pts(dd(c, 'mel_sensitivity'))} / "
        f"{pts(dd(d, 'mel_sensitivity'))} pts) y la balanced accuracy ({pts(dd(c, 'balanced_accuracy'))} / {pts(dd(d, 'balanced_accuracy'))}), "
        f"pero baja la accuracy ({pts(dd(c, 'accuracy'))} / {pts(dd(d, 'accuracy'))}) por tener menos `nv` y peor recall de `nv`.",
        f"3. Aun con fuga, `cnn_bilstm` queda en {td[c]['accuracy_mean'] * 100:.1f}% de accuracy y {td[c]['macro_f1_mean'] * 100:.1f}% de "
        f"Macro-F1, {(PAPER_ACCURACY - td[c]['accuracy_mean']) * 100:.1f} y {(PAPER_F1 - td[c]['macro_f1_mean']) * 100:.1f} pts por debajo del paper (94.82% / 93.35%).",
        "4. La partición por imagen explica una parte de la brecha con el paper, no toda; con estos experimentos no se puede "
        "atribuir el resto.",
        "5. La cifra válida de la tesis sigue siendo la del Protocolo B.",
    ]


def write_report(suite_dir: Path = SUITE_DIR, out_path: Path = OUT_MD, artifacts_dir: Path = OUT_ARTIFACTS) -> str:
    data = collect_report_data(suite_dir)
    text = render_report(data)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    for name in ("TEST_DONE.json", "VAL_REPREDICT_CHECK.json", "test_image_ids.json"):
        (artifacts_dir / name).write_text((suite_dir / name).read_text(encoding="utf-8"), encoding="utf-8")
    (artifacts_dir / "leak_breakdown.json").write_text(json.dumps(data["breakdown"], indent=2), encoding="utf-8")
    print(text, flush=True)
    return text


def main():
    parser = argparse.ArgumentParser(description="Evaluación de test para Protocolo A")
    parser.add_argument("--suite-dir", type=str, default=str(SUITE_DIR))
    g = parser.add_mutually_exclusive_group(required=True)
    g.add_argument("--verify-val", action="store_true", help="Re-predice val y compara (no abre test)")
    g.add_argument("--test", action="store_true", help="Evaluación única de test + informe")
    g.add_argument("--report-only", action="store_true", help="Informe desde archivos guardados")
    args = parser.parse_args()

    s_dir = Path(args.suite_dir)
    if args.verify_val:
        res = verify_val_reprediction(s_dir)
        print(f"VAL CHECK: {'PASS' if res['all_passed'] else 'FAIL'}")
        return 0 if res["all_passed"] else 1
    if args.test:
        evaluate_test_a_once(s_dir)
    write_report(s_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
