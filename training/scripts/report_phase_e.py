"""
Informe final de la Fase E (Adenda v4.0) — sin nueva evaluación.

Usa exclusivamente archivos ya guardados por `run_suite.py --phase-e`:
- `experiments/suite_main_v1/phase_e/` (`preregistro.json`, `TEST_DONE.json`, `ens9_test_*`,
  `val_repredicted/`),
- `test_labels.npy` de las corridas (idénticos en las 15).
No carga modelos, no predice, no modifica `TEST_DONE.json` ni umbrales.

Los IC 95% que la Fase E no guardó (Weighted-F1 y AUC macro en t; todos salvo 4 en `argmax`) se
calculan sobre `ens9_test_probs.npy` con el mismo bootstrap de la Fase E (1000 remuestreos,
`default_rng(42)`); se verifica que los 6 IC guardados del punto de operación se reproducen exactamente.

Salidas:
- `docs/resultados/fase_e/` (copia de artefactos JSON/CSV/TXT, sin `.npy` ni `.keras`).
- `docs/resultados/fase_e_test.md`.
"""

import os
import sys
import json
import shutil
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from scripts.run_suite import ALL_5_ARCHS, ENS9_ARCHS
from src.data.dataset_loader import CLASS_ORDER
from src.evaluation.metrics import _specificity_by_class, apply_mel_threshold, compute_metrics_from_arrays

SUITE_DIR = TRAINING_DIR / "experiments" / "suite_main_v1"
PHASE_E_DIR = SUITE_DIR / "phase_e"
OUT_DIR = REPO_ROOT / "docs" / "resultados" / "fase_e"
OUT_MD = REPO_ROOT / "docs" / "resultados" / "fase_e_test.md"
ARTIFACTS = (
    "preregistro.json",
    "mel_operating_point.json",
    "ens9_test_summary.json",
    "ens9_test_confusion_matrix.csv",
    "ens9_test_confusion_matrix_normalized.csv",
    "ens9_test_classification_report.txt",
)
MEL_IDX = CLASS_ORDER.index("mel")
LABEL_MAP = {c: i for i, c in enumerate(CLASS_ORDER)}
GATE = {"accuracy": 0.80, "balanced_accuracy": 0.65, "macro_f1": 0.65, "mel_recall": 0.65}
N_BOOT = 1000
BOOT_SEED = 42

# Cifras del abstract de Rajeshkumar & Chowdhary (2026), Front. Artif. Intell. 9:1808770
PAPER_ABSTRACT = {"accuracy": 0.9482, "precision": 0.9376, "recall": 0.9294, "f1": 0.9335}

CI_KEYS = (
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
    "mel_sensitivity", "mel_specificity", "mel_auc", "macro_auc_ovr",
)


def bootstrap_ci(y_true: np.ndarray, probs: np.ndarray, y_pred: np.ndarray) -> dict:
    """Mismo esquema de remuestreo que `run_suite._bootstrap_primary_candidate_test_ci`, con 2 métricas más."""
    rng = np.random.default_rng(BOOT_SEED)
    n = len(y_true)
    labels_idx = list(range(probs.shape[1]))
    samples = {k: np.empty(N_BOOT) for k in CI_KEYS}
    for b in range(N_BOOT):
        idx = rng.integers(0, n, size=n)
        yt, yp, pr = y_true[idx], y_pred[idx], probs[idx]
        samples["accuracy"][b] = accuracy_score(yt, yp)
        samples["balanced_accuracy"][b] = balanced_accuracy_score(yt, yp)
        samples["macro_f1"][b] = f1_score(yt, yp, average="macro", zero_division=0)
        samples["weighted_f1"][b] = f1_score(yt, yp, average="weighted", zero_division=0)
        samples["mel_sensitivity"][b] = recall_score(yt == MEL_IDX, yp == MEL_IDX, zero_division=0)
        samples["mel_specificity"][b] = _specificity_by_class(confusion_matrix(yt, yp, labels=labels_idx))[MEL_IDX]
        mel_bin = (yt == MEL_IDX).astype(int)
        samples["mel_auc"][b] = (
            roc_auc_score(mel_bin, pr[:, MEL_IDX]) if 0 < mel_bin.sum() < len(mel_bin) else np.nan
        )
        if len(np.unique(yt)) == len(labels_idx):
            onehot = np.eye(len(labels_idx))[yt]
            samples["macro_auc_ovr"][b] = float(np.mean(roc_auc_score(onehot, pr, average=None, multi_class="ovr")))
        else:
            samples["macro_auc_ovr"][b] = np.nan
    out = {}
    for k, arr in samples.items():
        valid = arr[~np.isnan(arr)]
        out[k] = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]
    return out


def _ens9_val_probs(prereg: dict) -> tuple[np.ndarray, np.ndarray]:
    rep_dir = PHASE_E_DIR / "val_repredicted"
    comp = prereg["primary_candidate"]["composition"]
    probs = np.mean([np.load(rep_dir / f"{c['arch']}_seed{c['seed']}_val_probs.npy") for c in comp], axis=0)
    probs = probs / np.maximum(np.sum(probs, axis=1, keepdims=True), 1e-12)
    return np.load(rep_dir / "val_labels.npy"), probs


def _load_test_labels() -> np.ndarray:
    labels = [np.load(p) for p in sorted(SUITE_DIR.glob("*/seed*/test_labels.npy"))]
    if len(labels) != 15 or any(not np.array_equal(labels[0], x) for x in labels):
        raise RuntimeError("Los test_labels.npy guardados no son 15 arreglos idénticos.")
    return labels[0]


def _summary_metrics(s: dict) -> dict:
    return {
        "accuracy": s["accuracy"],
        "balanced_accuracy": s["balanced_accuracy"],
        "macro_f1": s["macro_f1"],
        "weighted_f1": s["weighted_f1"],
        "mel_sensitivity": s["recall_melanoma"],
        "mel_specificity": s["mel_specificity"],
        "mel_auc": s["mel_auc"],
        "macro_auc_ovr": s["macro_auc_ovr"],
    }


def _ms(values: list[float]) -> str:
    return f"{np.mean(values):.4f} ± {np.std(values, ddof=0):.4f}"


def _ci(ci: list[float]) -> str:
    return f"[{ci[0]:.4f}, {ci[1]:.4f}]"


def build_report() -> str:
    prereg = json.loads((PHASE_E_DIR / "preregistro.json").read_text(encoding="utf-8"))
    test_done = json.loads((PHASE_E_DIR / "TEST_DONE.json").read_text(encoding="utf-8"))
    ens9_test = json.loads((PHASE_E_DIR / "ens9_test_summary.json").read_text(encoding="utf-8"))
    cm = np.loadtxt(PHASE_E_DIR / "ens9_test_confusion_matrix.csv", delimiter=",", dtype=int)
    cm_norm = np.loadtxt(PHASE_E_DIR / "ens9_test_confusion_matrix_normalized.csv", delimiter=",")

    primary = prereg["primary_candidate"]
    t = float(primary["selected_threshold"])
    tr = test_done["test_results"]
    guards = test_done["guards"]

    # --- Val (re-predicho, el mismo que fijó t) ---
    y_val, p_val = _ens9_val_probs(prereg)
    val_op, _, _, _ = compute_metrics_from_arrays(
        y_val, p_val, LABEL_MAP, MEL_IDX, y_pred=apply_mel_threshold(p_val, t, MEL_IDX), bootstrap_samples=0
    )
    val_am, _, _, _ = compute_metrics_from_arrays(y_val, p_val, LABEL_MAP, MEL_IDX, bootstrap_samples=0)
    if abs(val_op["macro_f1"] - primary["selected_val_metrics"]["macro_f1"]) > 1e-9:
        raise RuntimeError("Las métricas de val recalculadas no coinciden con preregistro.json.")

    # --- Test (arreglos guardados) ---
    y_test = _load_test_labels()
    p_test = np.load(PHASE_E_DIR / "ens9_test_probs.npy")
    pred_op = apply_mel_threshold(p_test, t, MEL_IDX)
    pred_am = np.argmax(p_test, axis=1)
    if not np.array_equal(confusion_matrix(y_test, pred_op, labels=list(range(7))), cm):
        raise RuntimeError("La matriz de confusión recalculada no coincide con la guardada.")
    ci_op = bootstrap_ci(y_test, p_test, pred_op)
    ci_am = bootstrap_ci(y_test, p_test, pred_am)
    for k, v in ens9_test["bootstrap_ci95_full"].items():
        if not np.allclose(ci_op[k], v, atol=1e-12):
            raise RuntimeError(f"El IC recalculado de '{k}' no reproduce el guardado por la Fase E.")

    test_op = _summary_metrics(ens9_test)
    test_am = _summary_metrics(tr["primary_candidate"]["argmax"])
    val_op_m = _summary_metrics(val_op)
    val_am_m = _summary_metrics(val_am)

    names = {
        "accuracy": "Accuracy",
        "balanced_accuracy": "Balanced accuracy",
        "macro_f1": "Macro-F1",
        "weighted_f1": "Weighted-F1",
        "mel_sensitivity": "Sensibilidad MEL",
        "mel_specificity": "Especificidad MEL",
        "mel_auc": "AUC MEL",
        "macro_auc_ovr": "AUC macro (OvR)",
    }
    gate_key = {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy",
                "macro_f1": "macro_f1", "mel_sensitivity": "mel_recall"}

    L = []
    L += [
        "# Fase E — Evaluación Única en Test (`suite_main_v1`)",
        "",
        f"- **Commit y tag evaluados:** `{guards['git_head'][:7]}` (`{guards['tag_name']}` → `{guards['tag_commit'][:7]}`); "
        f"`force_retest = {guards['force_retest']}`.",
        f"- **Fecha de la evaluación de test:** {test_done['completed_at'][:19].replace('T', ' ')} (única; `TEST_DONE.json`).",
        f"- **Fecha de generación del informe:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} "
        "(sin nueva inferencia: solo archivos guardados).",
        "- **Split:** protocolo B, `ham10000_grouped_seed42.csv` (agrupado por `lesion_id`), test `N = 1,431`.",
        "",
        "### Preregistro (fijado en val antes de abrir test)",
        "",
        "- **Candidato principal ENS-9:** promedio de probabilidades de `{densenet121, mobilenetv3, densenet121_bilstm}` "
        "× semillas `{42, 43, 44}` (9 modelos, receta `pretrained_v1`).",
        "- **Checkpoint:** `last_model.keras` (última época de cada corrida). **TTA:** desactivado.",
        "- **Regla del umbral MEL:** barrido de `t` en `[0.05, 0.60]` (paso `0.01`); intervalo contiguo que cumple los 4 "
        "criterios del gate en val; `t` = punto medio redondeado a `0.01`. Decisión: MEL si `p_mel >= t`; si no, `argmax` del resto.",
        f"- **Resultado con val re-predicho** (`predict_last_model_on_split`, misma función que test): intervalo "
        f"`[{primary['interval'][0]:.2f}, {primary['interval'][1]:.2f}]` ({primary['interval_points']} puntos), **`t = {t:.2f}`**.",
        f"- **Con val guardado** (`val_last_probs.npy`, referencia): intervalo "
        f"`[{primary['saved_val_reference']['interval'][0]:.2f}, {primary['saved_val_reference']['interval'][1]:.2f}]`, "
        f"`t = {primary['saved_val_reference']['selected_threshold']:.2f}` — **coincidente**.",
        "",
        "---",
        "",
        f"## 1. Resultado principal — ENS-9",
        "",
        f"### 1.1 Punto de operación `t = {t:.2f}`",
        "",
        "| Métrica | Val | Test | IC 95% test | Δ val→test | Gate test |",
        "|---|---:|---:|---|---:|:---:|",
    ]
    for k in CI_KEYS:
        g = ""
        if k in gate_key:
            thr = GATE[gate_key[k]]
            g = f"{'✓' if test_op[k] >= thr else '✗'} (≥ {thr:.2f})"
        L.append(
            f"| {names[k]} | {val_op_m[k]:.4f} | **{test_op[k]:.4f}** | {_ci(ci_op[k])} | "
            f"{test_op[k] - val_op_m[k]:+.4f} | {g or '—'} |"
        )
    n_ok = sum(test_op[k] >= GATE[gate_key[k]] for k in gate_key)
    L += [
        "",
        f"**Gate en test: NO ALCANZADO ({n_ok}/4 criterios).** Cumple accuracy y sensibilidad MEL; no cumple "
        f"balanced accuracy (`{test_op['balanced_accuracy']:.4f}`) ni Macro-F1 (`{test_op['macro_f1']:.4f}`, "
        f"a `{GATE['macro_f1'] - test_op['macro_f1']:.4f}` del umbral).",
        "",
        "### 1.2 Decisión `argmax` (referencia)",
        "",
        "| Métrica | Val | Test | IC 95% test | Δ val→test | Gate test |",
        "|---|---:|---:|---|---:|:---:|",
    ]
    for k in CI_KEYS:
        g = ""
        if k in gate_key:
            thr = GATE[gate_key[k]]
            g = f"{'✓' if test_am[k] >= thr else '✗'} (≥ {thr:.2f})"
        L.append(
            f"| {names[k]} | {val_am_m[k]:.4f} | {test_am[k]:.4f} | {_ci(ci_am[k])} | "
            f"{test_am[k] - val_am_m[k]:+.4f} | {g or '—'} |"
        )
    L += [
        "",
        "> IC 95%: bootstrap percentil, 1000 remuestreos (`default_rng(42)`). Los IC de accuracy, balanced accuracy, "
        "Macro-F1 y sensibilidad, especificidad y AUC de MEL en `t` son los guardados por la Fase E; el resto se calcularon "
        "después sobre `ens9_test_probs.npy` guardado con el mismo esquema de remuestreo (verificado: reproduce exactamente "
        "los 6 IC guardados). Val = val re-predicho (`phase_e/val_repredicted/`).",
        "",
        "---",
        "",
        f"## 2. Por clase en test — ENS-9 en `t = {t:.2f}`",
        "",
        "| Clase | Precisión val | Precisión test | Recall val | Recall test | F1 val | F1 test | Soporte val | Soporte test |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in CLASS_ORDER:
        v, s = val_op["per_class"][c], ens9_test["per_class"][c]
        L.append(
            f"| `{c}` | {v['precision']:.4f} | {s['precision']:.4f} | {v['recall']:.4f} | **{s['recall']:.4f}** | "
            f"{v['f1_score']:.4f} | {s['f1_score']:.4f} | {v['support']} | {s['support']} |"
        )
    header = "| Real \\ Predicho | " + " | ".join(f"`{c}`" for c in CLASS_ORDER) + " |"
    sep = "|---|" + "---:|" * len(CLASS_ORDER)
    L += ["", "### 2.1 Matriz de confusión (conteos)", "", header, sep]
    for i, c in enumerate(CLASS_ORDER):
        L.append(f"| `{c}` | " + " | ".join(f"**{v}**" if i == j else str(v) for j, v in enumerate(cm[i])) + " |")
    L += ["", "### 2.2 Matriz de confusión normalizada por fila (recall)", "", header, sep]
    for i, c in enumerate(CLASS_ORDER):
        L.append(f"| `{c}` | " + " | ".join(f"**{v:.3f}**" if i == j else f"{v:.3f}" for j, v in enumerate(cm_norm[i])) + " |")

    # --- Secundarios ---
    sec = tr["secondary_candidates"]
    L += [
        "",
        "---",
        "",
        "## 3. Candidatos secundarios — informativos, no seleccionados",
        "",
        "Se evaluaron en la misma pasada única de test con las reglas preregistradas. **No se usan para elegir modelo "
        "después de ver test**; el resultado de la tesis es ENS-9.",
        "",
        "### 3.1 Ensembles",
        "",
        "| Ensemble | Modelos | Decisión (`t`) | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | Macro-F1 `argmax` |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ens_rows = [("ENS-9 (principal)", primary["n_models"], primary["decision_mode"], t,
                 ens9_test, tr["primary_candidate"]["argmax"])]
    for key in ("ens_4_pretrained", "ens_all_5"):
        s, r = sec[key], prereg["secondary_candidates"][key]
        ens_rows.append((key, r["n_models"], s["decision_mode"], s["threshold_applied"], s["operating_point"], s["argmax"]))
    for arch in ALL_5_ARCHS:
        s, r = sec["arch_ensembles_3seeds"][arch], prereg["secondary_candidates"]["arch_ensembles_3seeds"][arch]
        ens_rows.append((s["name"], r["n_models"], s["decision_mode"], s["threshold_applied"], s["operating_point"], s["argmax"]))
    for name, n_models, mode, thr, op, am in ens_rows:
        dec = f"`t = {thr:.2f}`" if mode == "mel_threshold" else "`argmax` (gate no alcanzado en val)"
        L.append(
            f"| `{name}` | {n_models} | {dec} | {op['accuracy']:.4f} | {op['balanced_accuracy']:.4f} | "
            f"{op['macro_f1']:.4f} | {op['weighted_f1']:.4f} | {op['recall_melanoma']:.4f} | {op['mel_auc']:.4f} | "
            f"{am['macro_f1']:.4f} |"
        )
    L += [
        "",
        "### 3.2 Corridas individuales por arquitectura (`argmax`, media ± desviación estándar poblacional, 3 semillas)",
        "",
        "| Arquitectura | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | AUC macro |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    by_arch = {a: [] for a in ALL_5_ARCHS}
    for v in sec["individual_runs"].values():
        by_arch[v["arch"]].append(v["argmax"])
    for arch in ALL_5_ARCHS:
        rs = by_arch[arch]
        L.append(
            f"| `{arch}` | " + " | ".join(
                _ms([r[k] for r in rs])
                for k in ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "recall_melanoma", "mel_auc", "macro_auc_ovr")
            ) + " |"
        )

    # --- Paper ---
    cnn = by_arch["cnn_bilstm"]
    ens_cnn = sec["arch_ensembles_3seeds"]["cnn_bilstm"]["argmax"]
    L += [
        "",
        "---",
        "",
        "## 4. Comparación con el paper de referencia",
        "",
        "Rajeshkumar & Chowdhary (2026), *Improved CNN with BiLSTM model for early melanoma and skin lesion classification*, "
        "Front. Artif. Intell. 9:1808770 — cifras del abstract.",
        "",
        "| Modelo | Protocolo de split | Accuracy | F1 (paper, promedio no especificado) | Macro-F1 | Weighted-F1 |",
        "|---|---|---:|---:|---:|---:|",
        f"| CNN-BiLSTM del paper (abstract) | Por imagen (inferido: 7,010 train = 70% de 10,015) | "
        f"{PAPER_ABSTRACT['accuracy']*100:.2f}% | {PAPER_ABSTRACT['f1']*100:.2f}% | — | — |",
        f"| ENS-9, `t = {t:.2f}` (este trabajo) | B: agrupado por `lesion_id` | {test_op['accuracy']*100:.2f}% | — | "
        f"{test_op['macro_f1']*100:.2f}% | {test_op['weighted_f1']*100:.2f}% |",
        f"| ENS-9, `argmax` (este trabajo) | B | {test_am['accuracy']*100:.2f}% | — | "
        f"{test_am['macro_f1']*100:.2f}% | {test_am['weighted_f1']*100:.2f}% |",
        f"| `cnn_bilstm` individual, media ± std 3 semillas (`argmax`) | B | "
        f"{np.mean([r['accuracy'] for r in cnn])*100:.2f} ± {np.std([r['accuracy'] for r in cnn])*100:.2f}% | — | "
        f"{np.mean([r['macro_f1'] for r in cnn])*100:.2f} ± {np.std([r['macro_f1'] for r in cnn])*100:.2f}% | "
        f"{np.mean([r['weighted_f1'] for r in cnn])*100:.2f} ± {np.std([r['weighted_f1'] for r in cnn])*100:.2f}% |",
        f"| `ens_cnn_bilstm_3seeds` (`argmax`) | B | {ens_cnn['accuracy']*100:.2f}% | — | "
        f"{ens_cnn['macro_f1']*100:.2f}% | {ens_cnn['weighted_f1']*100:.2f}% |",
        "",
        "**Cómo leer la comparación:**",
        "",
        "- **F1 comparado:** el paper no indica si su F1 es macro o ponderado. En el paper, el promedio macro de la Tabla 4 "
        "(94.73%) queda cerca del F1 del abstract (93.35%), lo que sugiere un promedio macro. Por eso se muestran ambos: "
        "nuestro **Macro-F1** es la comparación más conservadora y el **Weighted-F1** la más favorable (con 67% de `nv` en test, "
        "el Weighted-F1 queda dominado por esa clase).",
        "- **El protocolo de split difiere:** el paper usa, por lo inferido, un split por imagen, donde fotos de la misma lesión "
        "pueden caer en train y test; la literatura atribuye a esa fuga una inflación de 5 a 10 puntos. Este trabajo usa el "
        "protocolo B (agrupado por `lesion_id`), sin lesiones compartidas entre particiones. Las cifras **no son directamente "
        "comparables**; la brecha mezcla diferencias de protocolo, de receta y de modelo.",
        "- **Coherencia interna del paper:** el abstract (94.82% / 93.35%) no coincide con sus Tablas 3 y 5 (98.7% / 97.7%); "
        "ver `docs/specs/guia_replicacion_cnn_bilstm.md` §6.",
        "- **`cnn_bilstm` no replica la receta del paper:** `scratch_v1` usa `batch_size=64` y `cosine_warmup` en vez de "
        "`batch_size=32` y `ReduceLROnPlateau`, y no incluye la fusión con descriptores ABCD.",
        "",
        "---",
        "",
        "## 5. Limitaciones",
        "",
        f"- **Clases con pocos casos en test:** `df` ({ens9_test['per_class']['df']['support']}), "
        f"`vasc` ({ens9_test['per_class']['vasc']['support']}), `akiec` ({ens9_test['per_class']['akiec']['support']}). "
        f"Un caso de `df` mueve su recall en ~0.06, y las métricas macro (balanced accuracy, Macro-F1) heredan esa varianza; "
        f"de ahí los IC anchos (`Macro-F1` {_ci(ci_op['macro_f1'])}).",
        f"- **Caída val→test:** Macro-F1 `{val_op_m['macro_f1']:.4f}` → `{test_op['macro_f1']:.4f}` "
        f"(`{test_op['macro_f1'] - val_op_m['macro_f1']:+.4f}`) y balanced accuracy "
        f"`{test_op['balanced_accuracy'] - val_op_m['balanced_accuracy']:+.4f}`. La sensibilidad MEL se sostiene "
        f"(`{val_op_m['mel_sensitivity']:.4f}` → `{test_op['mel_sensitivity']:.4f}`); la caída se concentra en el recall de "
        + ", ".join(
            f"`{c}` (`{val_op['per_class'][c]['recall']:.2f}` → `{ens9_test['per_class'][c]['recall']:.2f}`)"
            for c in ("akiec", "df", "vasc", "bcc")
        ) + ".",
        "- **Selección en val:** la composición de ENS-9 y la regla del umbral se eligieron a partir de resultados de val "
        "(Fase D2 y Adenda v3.1), y el umbral MEL se fijó en val. La estimación en val de ese candidato es optimista "
        "por construcción; la cifra válida es la de test.",
        "- **Un solo dataset:** HAM10000; sin validación externa (otros centros, dermatoscopios o poblaciones).",
        "- **Resolución de 224 px:** las imágenes se redimensionan a 224×224, lo que puede borrar detalles finos de la lesión.",
        "- **Umbral MEL fijado en val:** `t = 0.20` no se reajusta en test. Si la prevalencia de MEL cambia, la relación "
        "sensibilidad/especificidad cambia también.",
        "",
        "## Artefactos",
        "",
        "Copias versionadas en [`fase_e/`](fase_e/): " + ", ".join(f"`{a}`" for a in ARTIFACTS) + ". "
        "Los `.npy` y `.keras` permanecen en `training/experiments/suite_main_v1/` (ignorados por git).",
        "",
        "## Historial de cambios",
        f"- **{datetime.now().strftime('%Y-%m-%d')}:** Informe final de la Fase E (Adenda v4.0), generado con "
        "`training/scripts/report_phase_e.py` a partir de los archivos guardados de la evaluación única de test.",
    ]
    return "\n".join(L) + "\n"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name in ARTIFACTS:
        shutil.copy2(PHASE_E_DIR / name, OUT_DIR / name)
    OUT_MD.write_text(build_report(), encoding="utf-8")
    print(f"Informe: {OUT_MD}\nArtefactos: {OUT_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
