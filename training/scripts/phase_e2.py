"""
Fase E2 — Selección del mejor modelo individual a 384 px y evaluación final en test (Adenda v7.0).

Segundo y último uso del test B. El primero fue la Fase E de `main_v1` (27-oct-2026).

Candidatos (receta `pretrained_v2`, 384 px, `last_model.keras`, sin TTA):
`mobilenetv3`, `efficientnetv2s` y `densenet121`, cada uno con semilla 42
(`experiments/suite_main_v2_screen/`) y semillas 43 y 44 (`experiments/suite_main_v2/`).
`convnext_tiny` queda descartado en el cribado. No se combinan modelos: las 3 semillas solo miden estabilidad.

Etapas (CLI):
  --dry-run       Imprime candidatos y estado de las guardas. No escribe nada ni abre test.
  --preregister   Solo val: re-predice val, selecciona arquitectura (§2.2), modelo desplegable (§2.3),
                  temperatura (§2.4) y puntos de operación (§2.5); escribe `phase_e2/preregistro.json`
                  y lo copia a `docs/resultados/fase_e2/`. Nunca abre test.
  --test          Evaluación única en test (§3). Exige: tag `suite-main-v2-frozen` == HEAD,
                  preregistro existente (e idéntico al del tag) y ausencia de `phase_e2/TEST_DONE.json`
                  (salvo `--force-retest --retest-reason "<motivo>"`).

Las funciones puras (`select_architecture`, `deployable_seed`, `fit_temperature`, `operating_points`, ...)
no importan TensorFlow y se prueban en CPU en `tests/test_phase_e2.py`.
"""

from __future__ import annotations

import os
import sys
import json
import math
import shutil
import hashlib
import argparse
import subprocess
from decimal import Decimal, ROUND_HALF_UP
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

import numpy as np

# ---------------------------------------------------------------------------------------------
# Constantes del protocolo
# ---------------------------------------------------------------------------------------------
CLASS_ORDER = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
MEL_IDX = CLASS_ORDER.index("mel")
N_CLASSES = len(CLASS_ORDER)

ARCHS = ("mobilenetv3", "efficientnetv2s", "densenet121")
SEEDS = (42, 43, 44)
RECIPE = "pretrained_v2"
TAG_NAME = "suite-main-v2-frozen"

EXPERIMENTS_DIR = TRAINING_DIR / "experiments"
SCREEN_DIR = EXPERIMENTS_DIR / "suite_main_v2_screen"
SUITE_DIR = EXPERIMENTS_DIR / "suite_main_v2"
PHASE_DIR = SUITE_DIR / "phase_e2"
DOCS_PHASE_DIR = REPO_ROOT / "docs" / "resultados" / "fase_e2"
DOCS_PREREG_REL = "docs/resultados/fase_e2/preregistro.json"
SPLIT_CSV = TRAINING_DIR / "splits" / "ham10000_grouped_seed42.csv"

N_EXPECTED = 1431
MIN_ARGMAX_AGREE = 1428

GATE = {"accuracy": 0.80, "balanced_accuracy": 0.65, "macro_f1": 0.65, "mel_sensitivity": 0.65}
GAP_MAX = 0.15
AUC_TIE = 0.005
ALT_MARGIN = 0.02
HIGH_SENS_TARGET = 0.80
T_BOUNDS = (0.05, 20.0)

THRESHOLD_GRID = np.round(np.arange(1, 61) / 100.0, 2)          # 0.01 .. 0.60
YOUDEN_GRID = np.round(np.arange(1, 1000) / 1000.0, 3)          # 0.001 .. 0.999

MODES = ("argmax", "equilibrado", "alta_sensibilidad", "youden")
BOOT_METRICS = (
    "accuracy", "balanced_accuracy", "macro_f1", "weighted_f1",
    "mel_sensitivity", "mel_specificity", "mel_auc",
)

SCREEN_DISCARDED = {
    "convnext_tiny": (
        "Último de las 4 arquitecturas en Macro-F1 de última época en val (semilla 42, 384 px); "
        "no pasa a las semillas 43/44."
    )
}

FIRST_TEST_USE = {
    "phase": "Fase E de main_v1",
    "date": "2026-10-27",
    "tag": "suite-main-v1-frozen",
    "artifact": "experiments/suite_main_v1/phase_e/TEST_DONE.json",
}


# ---------------------------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------------------------
def _json_default(obj):
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    raise TypeError(f"No serializable: {type(obj)}")


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_json_default), encoding="utf-8")


def sha256_file(path: Path, n_chars: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    d = h.hexdigest()
    return d[:n_chars] if n_chars else d


def _round_half_up(x: float, step: str) -> float:
    return float(Decimal(str(x)).quantize(Decimal(step), rounding=ROUND_HALF_UP))


def _git(args: list[str], repo_root: Path) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=repo_root, capture_output=True, text=True, check=False)


def git_head(repo_root: Path = REPO_ROOT) -> str | None:
    r = _git(["rev-parse", "HEAD"], repo_root)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def git_tag_commit(tag: str, repo_root: Path = REPO_ROOT) -> str | None:
    r = _git(["rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"], repo_root)
    return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else None


def git_show_bytes(rev_path: str, repo_root: Path = REPO_ROOT) -> bytes | None:
    r = subprocess.run(["git", "show", rev_path], cwd=repo_root, capture_output=True, check=False)
    return r.stdout if r.returncode == 0 else None


# ---------------------------------------------------------------------------------------------
# Métricas
# ---------------------------------------------------------------------------------------------
def apply_mel_threshold(probs: np.ndarray, t: float, mel_idx: int = MEL_IDX) -> np.ndarray:
    """pred = mel si p_mel >= t; si no, argmax de las demás clases."""
    p = np.asarray(probs, dtype=np.float64)
    other = p.copy()
    other[:, mel_idx] = -np.inf
    preds = np.argmax(other, axis=1)
    preds[p[:, mel_idx] >= float(t)] = mel_idx
    return preds


def mel_binary_rates(y: np.ndarray, preds: np.ndarray, mel_idx: int = MEL_IDX) -> dict:
    y = np.asarray(y)
    preds = np.asarray(preds)
    t_mel = y == mel_idx
    p_mel = preds == mel_idx
    tp = int(np.sum(t_mel & p_mel))
    fn = int(np.sum(t_mel & ~p_mel))
    fp = int(np.sum(~t_mel & p_mel))
    tn = int(np.sum(~t_mel & ~p_mel))
    return {
        "mel_sensitivity": tp / (tp + fn) if (tp + fn) else 0.0,
        "mel_specificity": tn / (tn + fp) if (tn + fp) else 0.0,
        "mel_precision": tp / (tp + fp) if (tp + fp) else 0.0,
    }


def decision_metrics(y: np.ndarray, preds: np.ndarray, mel_idx: int = MEL_IDX) -> dict:
    """Métricas que dependen solo de la decisión (no de las probabilidades)."""
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    y = np.asarray(y, dtype=int)
    preds = np.asarray(preds, dtype=int)
    out = {
        "accuracy": float(accuracy_score(y, preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y, preds)),
        "macro_f1": float(f1_score(y, preds, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, preds, average="weighted", zero_division=0)),
    }
    out.update({k: float(v) for k, v in mel_binary_rates(y, preds, mel_idx).items()})
    return out


def mel_auc(y: np.ndarray, probs: np.ndarray, mel_idx: int = MEL_IDX) -> float:
    from sklearn.metrics import roc_auc_score

    b = (np.asarray(y) == mel_idx).astype(int)
    if b.min() == b.max():
        return float("nan")
    return float(roc_auc_score(b, np.asarray(probs)[:, mel_idx]))


def macro_auc_ovr(y: np.ndarray, probs: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, dtype=int)
    aucs = []
    for c in range(probs.shape[1]):
        b = (y == c).astype(int)
        if 0 < b.sum() < len(b):
            aucs.append(roc_auc_score(b, probs[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def full_metrics(y: np.ndarray, probs: np.ndarray, preds: np.ndarray, mel_idx: int = MEL_IDX) -> dict:
    """Decisión + AUC MEL + AUC macro + F1 por clase + matriz de confusión (conteos y normalizada)."""
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    y = np.asarray(y, dtype=int)
    preds = np.asarray(preds, dtype=int)
    m = decision_metrics(y, preds, mel_idx)
    m["mel_auc"] = mel_auc(y, probs, mel_idx)
    m["macro_auc_ovr"] = macro_auc_ovr(y, probs)
    labels = list(range(probs.shape[1]))
    prec, rec, f1, sup = precision_recall_fscore_support(y, preds, labels=labels, zero_division=0)
    m["per_class"] = {
        CLASS_ORDER[i]: {
            "precision": float(prec[i]), "recall": float(rec[i]),
            "f1": float(f1[i]), "support": int(sup[i]),
        }
        for i in labels
    }
    cm = confusion_matrix(y, preds, labels=labels)
    m["confusion_matrix"] = cm.astype(int).tolist()
    m["confusion_matrix_normalized"] = (cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)).tolist()
    return m


def mean_std(values) -> dict:
    arr = np.asarray(list(values), dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else float("nan"),
        "values": arr.tolist(),
    }


# ---------------------------------------------------------------------------------------------
# §2.2 Selección de arquitectura
# ---------------------------------------------------------------------------------------------
def _tiebreak(tied: list[str], auc_mean: dict, params: dict, auc_tie: float) -> tuple[str, str, dict]:
    if len(tied) == 1:
        return tied[0], "unica_dentro_del_margen", {}
    ranked = sorted(tied, key=lambda a: (-auc_mean[a], params[a], a))
    first, second = ranked[0], ranked[1]
    diff = auc_mean[first] - auc_mean[second]
    detail = {
        "ranking_auc_mel": [{"arch": a, "mel_auc_mean": auc_mean[a], "total_params": params[a]} for a in ranked],
        "auc_mel_diff_top2": diff,
        "auc_tie_threshold": auc_tie,
    }
    if diff < auc_tie:
        w = min((first, second), key=lambda a: (params[a], a))
        return w, "empate_auc_mel_menos_parametros", detail
    return first, "mayor_auc_mel", detail


def _apply_rule(table: dict, margin: float, use_gap_filter: bool, gap_max: float, auc_tie: float) -> dict:
    archs = list(table)
    discarded = [a for a in archs if use_gap_filter and table[a]["gap_acc_minus_macro_f1"] > gap_max]
    eligible = [a for a in archs if a not in discarded]
    if not eligible:
        raise RuntimeError("Ninguna arquitectura supera el filtro de brecha accuracy − Macro-F1.")
    f1_mean = {a: table[a]["macro_f1"]["mean"] for a in archs}
    best = max(eligible, key=lambda a: (f1_mean[a], a))
    tied = [a for a in eligible if f1_mean[best] - f1_mean[a] <= margin + 1e-12]
    tied.sort(key=lambda a: -f1_mean[a])
    auc_mean = {a: table[a]["mel_auc"]["mean"] for a in archs}
    params = {a: table[a]["total_params"] for a in archs}
    winner, reason, detail = _tiebreak(tied, auc_mean, params, auc_tie)
    return {
        "margin": margin,
        "gap_filter_applied": use_gap_filter,
        "discarded_by_gap": discarded,
        "best_mean_macro_f1_arch": best,
        "tied": tied,
        "winner": winner,
        "reason": reason,
        "tiebreak": detail,
    }


def select_architecture(
    val_metrics: dict,
    gap_max: float = GAP_MAX,
    auc_tie: float = AUC_TIE,
    alt_margin: float = ALT_MARGIN,
) -> dict:
    """
    Regla de §2.2. `val_metrics[arch]` = {"macro_f1": [por semilla], "accuracy": [...], "mel_auc": [...],
    "total_params": int, (opcional) "balanced_accuracy", "weighted_f1", "sec_per_epoch": [...]}.

    a. Media y desviación (ddof=1) de Macro-F1 entre semillas.
    b. δ = sqrt(media de las varianzas entre semillas de las arquitecturas).
    c. Filtro 1: descarta la arquitectura con brecha media accuracy − Macro-F1 > `gap_max`.
    d. Filtro 2: empatan con la mejor media las no descartadas a <= δ de ella.
    e. Desempate: mayor AUC MEL medio; si la diferencia entre las dos primeras < `auc_tie`,
       gana la de menos parámetros (de esas dos).
    f. Sensibilidad (informativa): (i) Macro-F1 puro sin margen ni filtro; (ii) margen fijo `alt_margin`.
    """
    table = {}
    for arch, m in val_metrics.items():
        f1 = np.asarray(m["macro_f1"], dtype=np.float64)
        acc = np.asarray(m["accuracy"], dtype=np.float64)
        row = {
            "n_seeds": int(len(f1)),
            "macro_f1": mean_std(f1),
            "accuracy": mean_std(acc),
            "mel_auc": mean_std(m["mel_auc"]),
            "gap_acc_minus_macro_f1": float(np.mean(acc - f1)),
            "total_params": int(m["total_params"]),
        }
        for opt in ("balanced_accuracy", "weighted_f1", "sec_per_epoch", "macro_auc_ovr"):
            if opt in m:
                row[opt] = mean_std(m[opt])
        row["macro_f1_variance"] = float(np.var(f1, ddof=1))
        table[arch] = row

    variances = [table[a]["macro_f1_variance"] for a in table]
    delta = float(math.sqrt(float(np.mean(variances))))

    main = _apply_rule(table, delta, True, gap_max, auc_tie)
    pure = _apply_rule(table, 0.0, False, gap_max, auc_tie)
    fixed = _apply_rule(table, alt_margin, True, gap_max, auc_tie)

    return {
        "per_arch": table,
        "delta": delta,
        "delta_definition": "sqrt(media de las varianzas ddof=1 de Macro-F1 entre semillas)",
        "gap_max": gap_max,
        "auc_tie": auc_tie,
        "discarded_by_gap": main["discarded_by_gap"],
        "best_mean_macro_f1_arch": main["best_mean_macro_f1_arch"],
        "tied": main["tied"],
        "winner": main["winner"],
        "reason": main["reason"],
        "tiebreak": main["tiebreak"],
        "sensitivity": {
            "macro_f1_puro": pure,
            "margen_delta": main,
            f"margen_fijo_{alt_margin:.2f}": fixed,
        },
    }


# ---------------------------------------------------------------------------------------------
# §2.3 Modelo desplegable
# ---------------------------------------------------------------------------------------------
def deployable_seed(f1_by_seed: dict) -> int:
    """Semilla con el Macro-F1 mediano; empates (misma distancia a la mediana) por semilla menor."""
    if not f1_by_seed:
        raise ValueError("f1_by_seed vacío")
    seeds = sorted(int(s) for s in f1_by_seed)
    vals = np.asarray([float(f1_by_seed[s]) for s in seeds])
    med = float(np.median(vals))
    return min(seeds, key=lambda s: (abs(float(f1_by_seed[s]) - med), s))


# ---------------------------------------------------------------------------------------------
# §2.4 Calibración por temperatura
# ---------------------------------------------------------------------------------------------
def probs_to_log(probs: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return np.log(np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0))


def softmax_T(log_probs: np.ndarray, T: float) -> np.ndarray:
    z = np.asarray(log_probs, dtype=np.float64) / float(T)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temperature(probs: np.ndarray, T: float) -> np.ndarray:
    """softmax(log(p) / T) == softmax(z / T), porque log(p) = z − logsumexp(z) por imagen."""
    return softmax_T(probs_to_log(probs), T)


def nll_at_T(log_probs: np.ndarray, y: np.ndarray, T: float) -> float:
    z = np.asarray(log_probs, dtype=np.float64) / float(T)
    zmax = z.max(axis=1, keepdims=True)
    lse = (zmax + np.log(np.exp(z - zmax).sum(axis=1, keepdims=True)))[:, 0]
    y = np.asarray(y, dtype=int)
    return float(np.mean(lse - z[np.arange(len(y)), y]))


def fit_temperature(log_probs: np.ndarray, y: np.ndarray, bounds: tuple = T_BOUNDS) -> float:
    """T > 0 que minimiza la NLL de softmax(log_probs / T); búsqueda acotada (Brent) en `bounds`."""
    from scipy.optimize import minimize_scalar

    lo, hi = float(bounds[0]), float(bounds[1])
    res = minimize_scalar(
        lambda T: nll_at_T(log_probs, y, T), bounds=(lo, hi), method="bounded",
        options={"xatol": 1e-6, "maxiter": 500},
    )
    return float(res.x)


# ---------------------------------------------------------------------------------------------
# §2.5 Puntos de operación
# ---------------------------------------------------------------------------------------------
def _passes_gate(m: dict, gate: dict) -> bool:
    return all(m[k] >= v for k, v in gate.items())


def _n_criteria(m: dict, gate: dict) -> int:
    return int(sum(m[k] >= v for k, v in gate.items()))


def youden_curve(y: np.ndarray, p_mel: np.ndarray, grid: np.ndarray, mel_idx: int = MEL_IDX):
    """Sens, spec y J de MEL contra el resto para la decisión p_mel >= t en cada t de `grid`."""
    y = np.asarray(y)
    p = np.asarray(p_mel, dtype=np.float64)
    pos = np.sort(p[y == mel_idx])
    neg = np.sort(p[y != mel_idx])
    tp = len(pos) - np.searchsorted(pos, grid, side="left")
    fp = len(neg) - np.searchsorted(neg, grid, side="left")
    sens = tp / max(len(pos), 1)
    spec = 1.0 - fp / max(len(neg), 1)
    return sens, spec, sens + spec - 1.0


def operating_points(
    probs: np.ndarray,
    y: np.ndarray,
    grid: np.ndarray = THRESHOLD_GRID,
    youden_grid: np.ndarray = YOUDEN_GRID,
    gate: dict = GATE,
    high_sens_target: float = HIGH_SENS_TARGET,
    mel_idx: int = MEL_IDX,
) -> dict:
    """
    Tres puntos de operación (§2.5) con la regla `pred = mel si p_mel >= t; si no, argmax del resto`:
    1. equilibrado: intervalo contiguo de t (rejilla) que cumple el gate; el más largo; t = punto medio
       redondeado a 0.01. Sin intervalo -> argmax + frontera.
    2. alta_sensibilidad: el t más alto de la rejilla con sensibilidad MEL >= `high_sens_target`.
    3. youden: t que maximiza J en `youden_grid` (punto medio del primer tramo contiguo de máximos,
       redondeado a 0.001).
    """
    probs = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y, dtype=int)
    grid = np.round(np.asarray(grid, dtype=np.float64), 2)
    argmax_m = decision_metrics(y, np.argmax(probs, axis=1), mel_idx)

    table = []
    for t in grid:
        m = decision_metrics(y, apply_mel_threshold(probs, float(t), mel_idx), mel_idx)
        m["t"] = float(t)
        m["passes_gate"] = _passes_gate(m, gate)
        m["n_criteria"] = _n_criteria(m, gate)
        table.append(m)

    # 1. Equilibrado
    segments, cur = [], []
    for row in table:
        if row["passes_gate"]:
            cur.append(row)
        elif cur:
            segments.append(cur)
            cur = []
    if cur:
        segments.append(cur)

    if segments:
        seg = max(segments, key=lambda s: (len(s), float(np.mean([r["macro_f1"] for r in s])), -s[0]["t"]))
        lo, hi = seg[0]["t"], seg[-1]["t"]
        t_mid = _round_half_up((lo + hi) / 2.0, "0.01")
        bal = {
            "status": "intervalo",
            "decision": "mel_threshold",
            "interval": [lo, hi],
            "interval_points": len(seg),
            "n_intervals": len(segments),
            "all_intervals": [[s[0]["t"], s[-1]["t"]] for s in segments],
            "touches_lower_bound": bool(abs(lo - float(grid[0])) < 1e-9),
            "touches_upper_bound": bool(abs(hi - float(grid[-1])) < 1e-9),
            "t": t_mid,
            "metrics": decision_metrics(y, apply_mel_threshold(probs, t_mid, mel_idx), mel_idx),
        }
    else:
        best_crit = max(table, key=lambda r: (r["n_criteria"], r["macro_f1"], -r["t"]))
        acc_ok = [r for r in table if r["accuracy"] >= gate["accuracy"]]
        best_acc = max(acc_ok, key=lambda r: (r["mel_sensitivity"], r["macro_f1"])) if acc_ok else None
        bal = {
            "status": "sin_intervalo",
            "decision": "argmax",
            "interval": None,
            "interval_points": 0,
            "n_intervals": 0,
            "touches_lower_bound": False,
            "touches_upper_bound": False,
            "t": None,
            "metrics": argmax_m,
            "frontier": {
                "max_criteria": {k: best_crit[k] for k in ("t", "n_criteria", *gate.keys())},
                "failing_at_max_criteria": [k for k, v in gate.items() if best_crit[k] < v],
                "acc_ge_gate_max_mel_sensitivity": (
                    {k: best_acc[k] for k in ("t", *gate.keys())} if best_acc else None
                ),
            },
        }

    # 2. Alta sensibilidad
    ok = [r for r in table if r["mel_sensitivity"] >= high_sens_target]
    if ok:
        t_hs = max(r["t"] for r in ok)
        hs = {
            "status": "alcanzado",
            "decision": "mel_threshold",
            "target": high_sens_target,
            "t": t_hs,
            "metrics": decision_metrics(y, apply_mel_threshold(probs, t_hs, mel_idx), mel_idx),
        }
    else:
        hs = {
            "status": "no_alcanzado",
            "decision": None,
            "target": high_sens_target,
            "t": None,
            "max_sensitivity_in_grid": float(max(r["mel_sensitivity"] for r in table)),
            "metrics": None,
        }

    # 3. Youden
    yg = np.round(np.asarray(youden_grid, dtype=np.float64), 3)
    _, _, J = youden_curve(y, probs[:, mel_idx], yg, mel_idx)
    jmax = float(J.max())
    is_max = J >= jmax - 1e-12
    i0 = int(np.argmax(is_max))
    i1 = i0
    while i1 + 1 < len(yg) and is_max[i1 + 1]:
        i1 += 1
    t_y = _round_half_up((float(yg[i0]) + float(yg[i1])) / 2.0, "0.001")
    yd = {
        "status": "ok",
        "decision": "mel_threshold",
        "t": t_y,
        "J": jmax,
        "max_run": [float(yg[i0]), float(yg[i1])],
        "metrics": decision_metrics(y, apply_mel_threshold(probs, t_y, mel_idx), mel_idx),
    }

    return {
        "equilibrado": bal,
        "alta_sensibilidad": hs,
        "youden": yd,
        "argmax_metrics": argmax_m,
        "grid": {"start": float(grid[0]), "stop": float(grid[-1]), "step": 0.01},
        "youden_grid": {"start": float(yg[0]), "stop": float(yg[-1]), "step": 0.001},
        "sweep_table": table,
    }


def predictions_for_mode(probs: np.ndarray, op: dict, mode: str, mel_idx: int = MEL_IDX):
    """Predicciones en `mode` usando los umbrales preregistrados `op`. None si el punto no aplica."""
    if mode == "argmax":
        return np.argmax(probs, axis=1), None
    point = op[mode]
    if point.get("decision") == "mel_threshold" and point.get("t") is not None:
        return apply_mel_threshold(probs, point["t"], mel_idx), float(point["t"])
    if mode == "equilibrado" and point.get("decision") == "argmax":
        return np.argmax(probs, axis=1), None
    return None, None


# ---------------------------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------------------------
def bootstrap_ci(
    y: np.ndarray,
    probs: np.ndarray,
    preds_by_mode: dict,
    n_boot: int = 1000,
    seed: int = 42,
    mel_idx: int = MEL_IDX,
) -> dict:
    """IC 95% percentil. Los mismos remuestreos se usan para todos los modos."""
    from sklearn.metrics import roc_auc_score

    y = np.asarray(y, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n = len(y)
    samples = {mode: {k: np.full(n_boot, np.nan) for k in BOOT_METRICS} for mode in preds_by_mode}
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y[idx]
        mb = (yt == mel_idx).astype(int)
        auc = roc_auc_score(mb, probs[idx, mel_idx]) if 0 < mb.sum() < n else np.nan
        for mode, preds in preds_by_mode.items():
            m = decision_metrics(yt, preds[idx], mel_idx)
            for k in BOOT_METRICS:
                samples[mode][k][b] = auc if k == "mel_auc" else m[k]
    out = {}
    for mode, d in samples.items():
        out[mode] = {}
        for k, arr in d.items():
            v = arr[~np.isnan(arr)]
            out[mode][k] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [None, None]
    return {"n_boot": n_boot, "seed": seed, "method": "percentil 2.5–97.5", "ci95": out}


# ---------------------------------------------------------------------------------------------
# Candidatos
# ---------------------------------------------------------------------------------------------
def candidate_runs(screen_dir: Path = SCREEN_DIR, suite_dir: Path = SUITE_DIR) -> list[dict]:
    runs = []
    for arch in ARCHS:
        for seed in SEEDS:
            base = screen_dir if seed == 42 else suite_dir
            run_dir = base / arch / f"seed{seed}"
            runs.append({"arch": arch, "seed": seed, "key": f"{arch}/seed{seed}", "run_dir": run_dir})
    return runs


def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(TRAINING_DIR))
    except ValueError:
        return str(p)


def load_run_artifacts(run: dict) -> dict:
    rd = Path(run["run_dir"])
    done = json.loads((rd / "DONE.json").read_text(encoding="utf-8"))
    if done.get("recipe") != RECIPE:
        raise RuntimeError(f"{run['key']}: receta {done.get('recipe')} != {RECIPE}")
    return {
        **run,
        "done": done,
        "val_last_probs": np.load(rd / "val_last_probs.npy"),
        "val_labels": np.load(rd / "val_labels.npy"),
        "checkpoint": rd / "last_model.keras",
    }


# ---------------------------------------------------------------------------------------------
# §2 Preregistro (solo val)
# ---------------------------------------------------------------------------------------------
def verify_val_repredicted(saved: np.ndarray, labels_saved: np.ndarray, y_new: np.ndarray, p_new: np.ndarray,
                           min_agree: int = MIN_ARGMAX_AGREE, n_expected: int | None = N_EXPECTED) -> dict:
    from sklearn.metrics import f1_score

    y_new = np.asarray(y_new)
    labels_ok = bool(len(y_new) == len(labels_saved) and np.array_equal(y_new, labels_saved))
    n = int(len(labels_saved))
    agree = int(np.sum(np.argmax(saved, axis=1) == np.argmax(p_new, axis=1))) if labels_ok else 0
    f1_saved = float(f1_score(labels_saved, np.argmax(saved, axis=1), average="macro", zero_division=0))
    f1_new = float(f1_score(labels_saved, np.argmax(p_new, axis=1), average="macro", zero_division=0)) if labels_ok else float("nan")
    n_ok = n_expected is None or n == n_expected
    return {
        "n": n,
        "n_expected": n_expected,
        "labels_same_order": labels_ok,
        "argmax_agree": agree,
        "argmax_agree_min": min_agree,
        "macro_f1_saved": f1_saved,
        "macro_f1_repredicted": f1_new,
        "delta_macro_f1": f1_new - f1_saved,
        "max_abs_prob_delta": float(np.max(np.abs(saved - p_new))) if labels_ok else float("nan"),
        "pass": bool(labels_ok and n_ok and agree >= min_agree),
    }


def _default_val_predict_fn():
    from scripts.run_suite import predict_last_model_on_split
    from train import _build_registry

    registry = _build_registry()

    def fn(run: dict):
        return predict_last_model_on_split(run["arch"], run["seed"], RECIPE, Path(run["run_dir"]), "val",
                                           registry=registry)
    return fn


def run_preregistration(
    runs: list[dict] | None = None,
    phase_dir: Path = PHASE_DIR,
    docs_dir: Path | None = DOCS_PHASE_DIR,
    repo_root: Path = REPO_ROOT,
    tag: str = TAG_NAME,
    val_predict_fn=None,
    split_csv: Path = SPLIT_CSV,
    n_expected: int | None = N_EXPECTED,
    min_agree: int = MIN_ARGMAX_AGREE,
    hash_checkpoints: bool = True,
) -> dict:
    """Etapa de val (§2). No abre ningún dato de test."""
    phase_dir = Path(phase_dir)
    if (phase_dir / "TEST_DONE.json").exists():
        raise RuntimeError("Preregistro bloqueado: ya existe TEST_DONE.json (el test ya se abrió).")
    if git_tag_commit(tag, repo_root) is not None:
        raise RuntimeError(f"Preregistro bloqueado: el tag '{tag}' ya existe; el preregistro está congelado.")

    runs = runs if runs is not None else candidate_runs()
    arts = [load_run_artifacts(r) for r in runs]
    for a in arts[1:]:
        if not np.array_equal(a["val_labels"], arts[0]["val_labels"]):
            raise RuntimeError(f"val_labels.npy de {a['key']} no coincide con el de {arts[0]['key']}.")
    y_val = arts[0]["val_labels"].astype(int)

    # §2.1 Verificación de val
    val_predict_fn = val_predict_fn or _default_val_predict_fn()
    rep_dir = phase_dir / "val_repredicted"
    rep_dir.mkdir(parents=True, exist_ok=True)
    verification, probs_rep = {}, {}
    for a in arts:
        y_new, p_new = val_predict_fn(a)
        p_new = np.asarray(p_new, dtype=np.float64)
        v = verify_val_repredicted(a["val_last_probs"], a["val_labels"], y_new, p_new, min_agree, n_expected)
        verification[a["key"]] = v
        np.save(rep_dir / f"{a['arch']}_seed{a['seed']}_val_probs.npy", p_new)
        probs_rep[a["key"]] = p_new
    np.save(rep_dir / "val_labels.npy", y_val)
    write_json(phase_dir / "val_verification.json", verification)
    failed = [k for k, v in verification.items() if not v["pass"]]
    if failed:
        raise RuntimeError(f"Verificación de val fallida en: {failed}. Ver {phase_dir / 'val_verification.json'}")

    # Métricas de val re-predicho (argmax, sin calibrar)
    run_val = {}
    for a in arts:
        p = probs_rep[a["key"]]
        m = decision_metrics(y_val, np.argmax(p, axis=1))
        m["mel_auc"] = mel_auc(y_val, p)
        m["macro_auc_ovr"] = macro_auc_ovr(y_val, p)
        run_val[a["key"]] = m

    # §2.2 Selección
    val_metrics = {}
    for arch in ARCHS:
        ka = [a for a in arts if a["arch"] == arch]
        val_metrics[arch] = {
            k: [run_val[a["key"]][k] for a in ka]
            for k in ("macro_f1", "accuracy", "mel_auc", "balanced_accuracy", "weighted_f1", "macro_auc_ovr")
        }
        val_metrics[arch]["sec_per_epoch"] = [float(a["done"]["sec_per_epoch"]) for a in ka]
        val_metrics[arch]["total_params"] = int(ka[0]["done"]["total_params"])
        val_metrics[arch]["seeds"] = [a["seed"] for a in ka]
    selection = select_architecture({k: {kk: vv for kk, vv in v.items() if kk != "seeds"}
                                     for k, v in val_metrics.items()})
    for arch in ARCHS:
        selection["per_arch"][arch]["seeds"] = val_metrics[arch]["seeds"]

    # §2.3 Modelo desplegable
    winner = selection["winner"]
    f1_by_seed = {a["seed"]: run_val[a["key"]]["macro_f1"] for a in arts if a["arch"] == winner}
    dep_seed = deployable_seed(f1_by_seed)

    # §2.4 Temperatura y §2.5 puntos de operación
    calibration, op_points = {}, {}
    for a in arts:
        p = probs_rep[a["key"]]
        T = fit_temperature(probs_to_log(p), y_val)
        pc = apply_temperature(p, T)
        auc_raw, auc_cal = mel_auc(y_val, p), mel_auc(y_val, pc)
        calibration[a["key"]] = {
            "T": T,
            "nll_before": nll_at_T(probs_to_log(p), y_val, 1.0),
            "nll_after": nll_at_T(probs_to_log(p), y_val, T),
            "argmax_unchanged": int(np.sum(np.argmax(p, 1) == np.argmax(pc, 1))),
            "n": int(len(y_val)),
            "mel_auc_raw": auc_raw,
            "mel_auc_calibrated": auc_cal,
            "mel_auc_delta": auc_cal - auc_raw,
            "at_bound": bool(T <= T_BOUNDS[0] + 1e-3 or T >= T_BOUNDS[1] - 1e-3),
        }
        if calibration[a["key"]]["argmax_unchanged"] != len(y_val):
            raise RuntimeError(f"{a['key']}: la temperatura cambió el argmax (no debería ocurrir).")
        op = operating_points(pc, y_val)
        op.pop("sweep_table")
        op_points[a["key"]] = op

    split_hash = sha256_file(split_csv)
    candidates = []
    for a in arts:
        c = {
            "key": a["key"], "arch": a["arch"], "seed": a["seed"], "recipe": RECIPE,
            "run_dir": _rel(a["run_dir"]),
            "checkpoint": _rel(a["checkpoint"]),
            "checkpoint_type": "last_model.keras",
            "tta": False,
            "input_size": 384,
            "done_split_hash": a["done"].get("split_hash"),
            "total_params": int(a["done"]["total_params"]),
            "sec_per_epoch": float(a["done"]["sec_per_epoch"]),
        }
        if hash_checkpoints:
            c["checkpoint_sha256"] = sha256_file(a["checkpoint"])
        candidates.append(c)

    payload = {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "git_head_at_preregistration": git_head(repo_root),
        "adenda": "v7.0",
        "test_use": {
            "use_number": 2,
            "statement": (
                "Segundo y último uso del test B (partición agrupada ham10000_grouped_seed42.csv). "
                "El primero fue la Fase E de main_v1 (27-oct-2026). Toda la selección, la temperatura y "
                "los umbrales se fijan solo en val antes de abrir test."
            ),
            "first_use": FIRST_TEST_USE,
        },
        "split": {"csv": _rel(split_csv), "sha256": split_hash, "sha256_16": split_hash[:16]},
        "rules": {
            "no_combination": "Sin ensembles entre arquitecturas ni promedio de semillas.",
            "checkpoint_policy": "last_model.keras",
            "tta": False,
            "selection_metric": "Macro-F1 en val (última época, argmax), val re-predicho",
            "gap_filter": f"descarta si media(accuracy − Macro-F1) > {GAP_MAX}",
            "tie_margin": "δ = sqrt(media de las varianzas ddof=1 de Macro-F1 entre semillas)",
            "tiebreak": f"mayor AUC MEL medio; si la diferencia entre las dos primeras < {AUC_TIE}, "
                        "gana la de menos parámetros (de esas dos)",
            "sensitivity": f"(i) Macro-F1 puro sin margen ni filtro; (ii) margen fijo {ALT_MARGIN} con el mismo filtro y desempate",
            "deployable": "semilla con el Macro-F1 mediano en val (empates por semilla menor)",
            "temperature": f"T en [{T_BOUNDS[0]}, {T_BOUNDS[1]}] minimizando la NLL de softmax(log(p)/T) en val re-predicho",
            "decision_rule": "pred = mel si p_mel >= t; si no, argmax de las demás clases",
            "gate": GATE,
            "threshold_grid": {"start": 0.01, "stop": 0.60, "step": 0.01},
            "balanced_point": "intervalo contiguo que cumple el gate (el más largo); t = punto medio redondeado a 0.01; sin intervalo -> argmax",
            "high_sensitivity_point": f"t más alto de la rejilla con sensibilidad MEL >= {HIGH_SENS_TARGET}",
            "youden_point": "max J = sens + spec − 1 (MEL vs resto) en rejilla 0.001–0.999; punto medio del primer tramo de máximos, redondeado a 0.001",
            "test_does_not_change_selection": True,
        },
        "candidates": candidates,
        "screen_discarded": SCREEN_DISCARDED,
        "val_verification": verification,
        "val_metrics_repredicted": run_val,
        "selection": selection,
        "deployable": {
            "arch": winner,
            "seed": dep_seed,
            "key": f"{winner}/seed{dep_seed}",
            "macro_f1_by_seed": f1_by_seed,
            "T": calibration[f"{winner}/seed{dep_seed}"]["T"],
        },
        "calibration": calibration,
        "operating_points": op_points,
    }

    write_json(phase_dir / "preregistro.json", payload)
    if docs_dir is not None:
        Path(docs_dir).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(phase_dir / "preregistro.json", Path(docs_dir) / "preregistro.json")
        shutil.copyfile(phase_dir / "val_verification.json", Path(docs_dir) / "val_verification.json")
    return payload


# ---------------------------------------------------------------------------------------------
# §3 Guardas y evaluación única en test
# ---------------------------------------------------------------------------------------------
def inspect_guards(phase_dir: Path = PHASE_DIR, repo_root: Path = REPO_ROOT, tag: str = TAG_NAME,
                   docs_prereg_rel: str = DOCS_PREREG_REL) -> dict:
    phase_dir = Path(phase_dir)
    head = git_head(repo_root)
    tag_commit = git_tag_commit(tag, repo_root)
    prereg = phase_dir / "preregistro.json"
    tagged = git_show_bytes(f"{tag}:{docs_prereg_rel}", repo_root) if tag_commit else None
    matches = bool(prereg.exists() and tagged is not None and tagged == prereg.read_bytes())
    return {
        "git_head": head,
        "tag": tag,
        "tag_commit": tag_commit,
        "tag_exists": tag_commit is not None,
        "tag_points_to_head": tag_commit is not None and tag_commit == head,
        "preregistro_exists": prereg.exists(),
        "preregistro_matches_tagged_copy": matches,
        "test_done_exists": (phase_dir / "TEST_DONE.json").exists(),
    }


def verify_test_guards(phase_dir: Path = PHASE_DIR, repo_root: Path = REPO_ROOT, tag: str = TAG_NAME,
                       force_retest: bool = False, retest_reason: str | None = None,
                       docs_prereg_rel: str = DOCS_PREREG_REL) -> dict:
    st = inspect_guards(phase_dir, repo_root, tag, docs_prereg_rel)
    if not st["tag_exists"]:
        raise RuntimeError(f"Test bloqueado: no existe el tag '{tag}'.")
    if not st["tag_points_to_head"]:
        raise RuntimeError(f"Test bloqueado: el tag '{tag}' ({st['tag_commit'][:8]}) no apunta a HEAD "
                           f"({(st['git_head'] or '?')[:8]}).")
    if not st["preregistro_exists"]:
        raise RuntimeError("Test bloqueado: no existe phase_e2/preregistro.json.")
    if not st["preregistro_matches_tagged_copy"]:
        raise RuntimeError(f"Test bloqueado: phase_e2/preregistro.json no es idéntico a {docs_prereg_rel} en el tag.")
    if st["test_done_exists"] and not (force_retest and retest_reason and retest_reason.strip()):
        raise RuntimeError("Test bloqueado: ya existe phase_e2/TEST_DONE.json. Repetir exige "
                           "--force-retest --retest-reason '<motivo>'.")
    st["force_retest"] = bool(force_retest)
    st["retest_reason"] = retest_reason
    return st


def _default_test_frames_fn(split_csv: Path = SPLIT_CSV):
    """Rutas de test que construye el loader de 384 px; comprueba que coinciden con el CSV."""
    import pandas as pd
    from scripts.run_suite import _eval_recipe_config
    from src.data.dataset_loader import DatasetLoader, CLASS_ORDER as LOADER_ORDER

    if tuple(LOADER_ORDER) != CLASS_ORDER:
        raise RuntimeError(f"CLASS_ORDER del loader {LOADER_ORDER} != {CLASS_ORDER}")
    cfg = _eval_recipe_config(ARCHS[0], 42, RECIPE)
    loader = DatasetLoader(cfg, lambda x: x)
    if loader.input_size != 384 or "processed_384" not in str(loader.data_dir):
        raise RuntimeError(f"El loader no es de 384 px: input_size={loader.input_size}, data_dir={loader.data_dir}")
    _, _, test_df = loader.load_split_frames()
    csv = pd.read_csv(split_csv)
    csv_ids = csv.loc[csv["split"] == "test", "image_id"].tolist()
    ids = test_df["image_id"].tolist()
    check = {
        "n_loader": len(ids),
        "n_csv": len(csv_ids),
        "same_set": set(ids) == set(csv_ids),
        "same_order_as_csv": ids == csv_ids,
        "all_paths_processed_384": bool(all("processed_384" in str(p) for p in test_df["path"])),
        "data_dir": str(loader.data_dir),
    }
    if not (check["n_loader"] == N_EXPECTED == check["n_csv"] and check["same_set"] and check["all_paths_processed_384"]):
        raise RuntimeError(f"Rutas de test del loader no coinciden con el CSV: {check}")
    return ids, test_df["label_idx"].to_numpy(dtype=int), check


def _default_test_predict_fn():
    from scripts.run_suite import predict_last_model_on_split
    from train import _build_registry

    registry = _build_registry()

    def fn(run: dict):
        return predict_last_model_on_split(run["arch"], run["seed"], RECIPE, Path(run["run_dir"]), "test",
                                           registry=registry)
    return fn


def aggregate_by_arch(per_run: dict, keys_by_arch: dict) -> dict:
    scalar = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mel_sensitivity",
              "mel_specificity", "mel_precision", "mel_auc", "macro_auc_ovr")
    out = {}
    for arch, keys in keys_by_arch.items():
        out[arch] = {}
        for mode in MODES:
            ms = [per_run[k][mode] for k in keys if per_run[k][mode].get("applies")]
            if len(ms) != len(keys):
                out[arch][mode] = {"applies": False, "n_runs": len(ms)}
                continue
            agg = {"applies": True, "n_runs": len(ms)}
            for s in scalar:
                agg[s] = mean_std([m[s] for m in ms])
            agg["per_class_f1"] = {c: mean_std([m["per_class"][c]["f1"] for m in ms]) for c in CLASS_ORDER}
            agg["thresholds"] = [m.get("threshold") for m in ms]
            out[arch][mode] = agg
    return out


def run_test_stage(
    runs: list[dict] | None = None,
    phase_dir: Path = PHASE_DIR,
    docs_dir: Path | None = DOCS_PHASE_DIR,
    repo_root: Path = REPO_ROOT,
    tag: str = TAG_NAME,
    test_predict_fn=None,
    test_frames_fn=None,
    force_retest: bool = False,
    retest_reason: str | None = None,
    n_boot: int = 1000,
    docs_prereg_rel: str = DOCS_PREREG_REL,
    verify_checkpoint_hashes: bool = True,
) -> dict:
    """§3: guardas -> lectura del preregistro -> una sola pasada sobre test -> TEST_DONE.json."""
    phase_dir = Path(phase_dir)
    guards = verify_test_guards(phase_dir, repo_root, tag, force_retest, retest_reason, docs_prereg_rel)
    prereg = json.loads((phase_dir / "preregistro.json").read_text(encoding="utf-8"))

    runs = runs if runs is not None else candidate_runs()
    keys = [r["key"] for r in runs]
    prereg_keys = [c["key"] for c in prereg["candidates"]]
    if keys != prereg_keys:
        raise RuntimeError(f"Los candidatos {keys} no coinciden con el preregistro {prereg_keys}.")
    if verify_checkpoint_hashes:
        for r, c in zip(runs, prereg["candidates"]):
            if "checkpoint_sha256" in c:
                h = sha256_file(Path(r["run_dir"]) / "last_model.keras")
                if h != c["checkpoint_sha256"]:
                    raise RuntimeError(f"{r['key']}: el hash de last_model.keras cambió desde el preregistro.")

    # 1. Rutas de test
    test_frames_fn = test_frames_fn or _default_test_frames_fn
    image_ids, labels_loader, loader_check = test_frames_fn()
    labels_loader = np.asarray(labels_loader, dtype=int)

    # 2. Predicción única
    test_predict_fn = test_predict_fn or _default_test_predict_fn()
    test_dir = phase_dir / "test"
    probs_raw = {}
    for r in runs:
        y_t, p_t = test_predict_fn(r)
        y_t = np.asarray(y_t, dtype=int)
        p_t = np.asarray(p_t, dtype=np.float64)
        if not np.array_equal(y_t, labels_loader):
            raise RuntimeError(f"{r['key']}: etiquetas de test no coinciden con el orden del loader.")
        rd = test_dir / f"{r['arch']}_seed{r['seed']}"
        rd.mkdir(parents=True, exist_ok=True)
        np.save(rd / "test_probs.npy", p_t)
        np.save(rd / "test_labels.npy", y_t)
        write_json(rd / "test_image_ids.json", list(image_ids))
        probs_raw[r["key"]] = p_t
    y = labels_loader

    # 3-4. Temperatura y umbrales preregistrados
    per_run = {}
    for r in runs:
        k = r["key"]
        T = float(prereg["calibration"][k]["T"])
        p_raw = probs_raw[k]
        pc = apply_temperature(p_raw, T)
        op = prereg["operating_points"][k]
        per_run[k] = {"T": T}
        for mode in MODES:
            preds, t = predictions_for_mode(pc, op, mode)
            if preds is None:
                per_run[k][mode] = {"applies": False, "reason": op[mode].get("status")}
                continue
            m = full_metrics(y, pc, preds)
            m["mel_auc_raw"] = mel_auc(y, p_raw)
            m["threshold"] = t
            m["decision"] = "argmax" if t is None else "mel_threshold"
            m["applies"] = True
            per_run[k][mode] = m
        write_json(test_dir / f"{r['arch']}_seed{r['seed']}" / "test_summary.json", per_run[k])

    keys_by_arch = {a: [r["key"] for r in runs if r["arch"] == a] for a in ARCHS}
    by_arch = aggregate_by_arch(per_run, keys_by_arch)

    # 5. Modelo desplegable con IC 95%
    dk = prereg["deployable"]["key"]
    pc_dep = apply_temperature(probs_raw[dk], float(prereg["calibration"][dk]["T"]))
    preds_by_mode = {}
    for mode in MODES:
        preds, _ = predictions_for_mode(pc_dep, prereg["operating_points"][dk], mode)
        if preds is not None:
            preds_by_mode[mode] = preds
    boot = bootstrap_ci(y, pc_dep, preds_by_mode, n_boot=n_boot, seed=42)
    deployable = {
        "key": dk,
        "arch": prereg["deployable"]["arch"],
        "seed": prereg["deployable"]["seed"],
        "T": prereg["deployable"]["T"],
        "metrics": per_run[dk],
        "bootstrap": boot,
        "gate": GATE,
        "gate_test": {
            mode: {c: bool(per_run[dk][mode][c] >= v) for c, v in GATE.items()}
            for mode in MODES if per_run[dk][mode].get("applies")
        },
    }

    write_json(phase_dir / "test_loader_check.json", loader_check)
    write_json(phase_dir / "test_summary_runs.json", per_run)
    write_json(phase_dir / "test_summary_archs.json", by_arch)
    write_json(phase_dir / "deployable_test_summary.json", deployable)
    for mode in MODES:
        if per_run[dk][mode].get("applies"):
            np.savetxt(phase_dir / f"deployable_test_cm_{mode}.csv",
                       np.asarray(per_run[dk][mode]["confusion_matrix"]), fmt="%d", delimiter=",")
            np.savetxt(phase_dir / f"deployable_test_cm_{mode}_normalized.csv",
                       np.asarray(per_run[dk][mode]["confusion_matrix_normalized"]), fmt="%.6f", delimiter=",")

    # 6. TEST_DONE
    done = {
        "completed_at": datetime.now().isoformat(timespec="seconds"),
        "commit": guards["git_head"],
        "tag": tag,
        "tag_commit": guards["tag_commit"],
        "force_retest": guards["force_retest"],
        "retest_reason": guards["retest_reason"],
        "test_use_number": 2,
        "n_test": int(len(y)),
        "deployable": dk,
        "selected_arch": prereg["selection"]["winner"],
    }
    write_json(phase_dir / "TEST_DONE.json", done)

    if docs_dir is not None:
        docs_dir = Path(docs_dir)
        docs_dir.mkdir(parents=True, exist_ok=True)
        for name in ("test_loader_check.json", "test_summary_runs.json", "test_summary_archs.json",
                     "deployable_test_summary.json", "TEST_DONE.json"):
            shutil.copyfile(phase_dir / name, docs_dir / name)
        for f in phase_dir.glob("deployable_test_cm_*.csv"):
            shutil.copyfile(f, docs_dir / f.name)
    return {"guards": guards, "per_run": per_run, "by_arch": by_arch, "deployable": deployable, "done": done}


# ---------------------------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------------------------
def print_dry_run() -> None:
    st = inspect_guards()
    print("Fase E2 — dry run (no escribe nada, no abre test)")
    for k, v in st.items():
        print(f"  {k:34s}: {v}")
    print("Candidatos:")
    for r in candidate_runs():
        rd = Path(r["run_dir"])
        print(f"  {r['key']:24s} {_rel(rd):55s} DONE={'sí' if (rd / 'DONE.json').exists() else 'NO'} "
              f"last_model={'sí' if (rd / 'last_model.keras').exists() else 'NO'}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Fase E2 (Adenda v7.0)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--dry-run", action="store_true")
    g.add_argument("--preregister", action="store_true")
    g.add_argument("--test", action="store_true")
    ap.add_argument("--force-retest", action="store_true")
    ap.add_argument("--retest-reason", type=str, default=None)
    args = ap.parse_args()

    if args.dry_run:
        print_dry_run()
        return 0
    if args.preregister:
        p = run_preregistration()
        sel = p["selection"]
        print(f"Ganador: {sel['winner']} ({sel['reason']}); δ = {sel['delta']:.4f}; empatados = {sel['tied']}")
        print(f"Desplegable: {p['deployable']['key']} (T = {p['deployable']['T']:.4f})")
        return 0
    if args.test:
        res = run_test_stage(force_retest=args.force_retest, retest_reason=args.retest_reason)
        print(f"TEST_DONE: {res['done']}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
