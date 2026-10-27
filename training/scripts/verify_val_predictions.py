"""
Verificación final previa al tag (Adenda v3.3 punto 2, criterio corregido en Adenda v3.4 punto 2).

Para cada una de las 15 corridas de `suite_main_v1` carga `last_model.keras`, predice val con
`DatasetLoader` y el `preprocess_fn` actuales (sin TTA), mediante la misma función que la Fase E
usará sobre test (`run_suite.predict_last_model_on_split`), y compara con `val_last_probs.npy`.

Criterio vigente (v3.4):
- mismo `argmax` en al menos 1,428 de 1,431 imágenes;
- |ΔMacro-F1| <= 0.001 respecto al guardado (`DONE.json`, última época);
- `len(val_labels) = 1431` y mismo orden de etiquetas que `val_labels.npy`.
El Δmax de probabilidad y la accuracy se reportan como dato informativo (ruido de float16).

Además predice `mobilenetv3/seed44` dos veces seguidas y reporta el Δmax entre ambas predicciones.

Escribe `docs/resultados/verificacion_prediccion_val.md`. Sale con código 1 si alguna corrida falla.
No abre test.
"""

import os
import sys
import json
import subprocess
from datetime import datetime
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from scripts.run_suite import (
    _get_git_head,
    build_execution_plan,
    load_suite_spec,
    predict_last_model_on_split,
)

N_VAL = 1431
MIN_ARGMAX_MATCH = 1428
MAX_ABS_DELTA_F1 = 0.001
REPEAT_RUN = ("mobilenetv3", 44)


def verify_run(run_dir: Path, arch: str, seed: int, recipe: str, registry) -> dict:
    saved_probs = np.load(run_dir / "val_last_probs.npy")
    saved_labels = np.load(run_dir / "val_labels.npy")
    done = json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))
    saved_f1 = float(done["val_last_epoch"]["macro_f1"])
    saved_acc = float(done["val_last_epoch"]["accuracy"])

    y_val, probs = predict_last_model_on_split(arch, seed, recipe, run_dir, "val", registry=registry)

    labels_ok = (
        len(y_val) == N_VAL
        and len(saved_labels) == N_VAL
        and np.array_equal(y_val, saved_labels)
    )
    shape_ok = probs.shape == saved_probs.shape
    dmax = float(np.max(np.abs(probs.astype(np.float64) - saved_probs.astype(np.float64)))) if shape_ok else float("inf")
    pred_new = np.argmax(probs, axis=1)
    pred_saved = np.argmax(saved_probs, axis=1)
    argmax_match = int(np.sum(pred_new == pred_saved)) if shape_ok else 0

    new_f1 = float(f1_score(saved_labels, pred_new, average="macro", zero_division=0))
    new_acc = float(accuracy_score(saved_labels, pred_new))

    checks = {
        "argmax": argmax_match >= MIN_ARGMAX_MATCH,
        "macro_f1": abs(new_f1 - saved_f1) <= MAX_ABS_DELTA_F1,
        "labels": labels_ok,
    }
    return {
        "run": f"{arch}/seed{seed}",
        "n_labels": int(len(y_val)),
        "dmax": dmax,
        "argmax_match": argmax_match,
        "saved_macro_f1": saved_f1,
        "new_macro_f1": new_f1,
        "saved_accuracy": saved_acc,
        "new_accuracy": new_acc,
        "checks": checks,
        "passed": all(checks.values()),
    }


def repeat_prediction_check(suite_dir: Path, registry) -> dict:
    arch, seed = REPEAT_RUN
    run_dir = suite_dir / arch / f"seed{seed}"
    recipe = "pretrained_v1"
    _, p1 = predict_last_model_on_split(arch, seed, recipe, run_dir, "val", registry=registry)
    _, p2 = predict_last_model_on_split(arch, seed, recipe, run_dir, "val", registry=registry)
    return {
        "run": f"{arch}/seed{seed}",
        "dmax": float(np.max(np.abs(p1.astype(np.float64) - p2.astype(np.float64)))),
        "argmax_match": int(np.sum(np.argmax(p1, axis=1) == np.argmax(p2, axis=1))),
    }


def _worktree_clean() -> bool:
    res = subprocess.run(
        ["git", "status", "--porcelain"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    return res.returncode == 0 and not res.stdout.strip()


def write_report(results: list[dict], repeat: dict, out_md: Path) -> None:
    n_pass = sum(r["passed"] for r in results)
    dmaxes = [r["dmax"] for r in results]
    lines = [
        "# Verificación de Re-predicción en Validación (`suite_main_v1`) — Adenda v3.3 / v3.4",
        "",
        f"- **Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Commit Git:** `{_get_git_head()}` "
        f"({'árbol de trabajo limpio' if _worktree_clean() else 'con cambios sin commit'})",
        "- **Procedimiento:** `last_model.keras` recargado y predicho sobre val con `DatasetLoader` y el "
        "`preprocess_fn` actuales, sin TTA, mediante `run_suite.predict_last_model_on_split` "
        "(la misma función que la Fase E usa sobre test); comparación contra `val_last_probs.npy` y "
        "`DONE.json` (`val_last_epoch`).",
        f"- **Criterio vigente (Adenda v3.4):** `argmax` igual en `>= {MIN_ARGMAX_MATCH:,} / {N_VAL:,}`; "
        f"`|ΔMacro-F1| <= {MAX_ABS_DELTA_F1}`; `len(val_labels) = 1,431` y mismo orden que `val_labels.npy`. "
        "El Δmax de probabilidad y la accuracy son informativos.",
        "- **Criterio original (Adenda v3.3, sustituido):** además exigía `Δmax < 1e-3` y Macro-F1/accuracy "
        "iguales a 3 decimales; resultó inalcanzable con inferencia en `mixed_float16` (ver nota).",
        "- **Estado del conjunto de test:** **INTACTO (0 lecturas de test)**.",
        f"- **Resultado:** **{n_pass} / {len(results)} corridas superan todos los criterios.**",
        "",
        "| Corrida | N val | Etiquetas (orden) | `argmax` coincidente | Macro-F1 guardado | Macro-F1 recalculado | ΔMacro-F1 | Δmax prob. (info) | Accuracy guardada → recalculada (info) | Resultado |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|",
    ]
    for r in results:
        c = r["checks"]
        lines.append(
            f"| `{r['run']}` | {r['n_labels']:,} | {'OK' if c['labels'] else 'FAIL'} | "
            f"{r['argmax_match']:,} / {N_VAL:,} | "
            f"{r['saved_macro_f1']:.4f} | {r['new_macro_f1']:.4f} | {r['new_macro_f1'] - r['saved_macro_f1']:+.4f} | "
            f"{r['dmax']:.2e} | {r['saved_accuracy']:.4f} → {r['new_accuracy']:.4f} | "
            f"{'**PASS**' if r['passed'] else '**FAIL** (' + ', '.join(k for k, v in c.items() if not v) + ')'} |"
        )
    lines.extend([
        "",
        "## Doble predicción consecutiva (código actual)",
        "",
        f"`{repeat['run']}` predicho dos veces seguidas con `predict_last_model_on_split` en el mismo proceso: "
        f"**Δmax = {repeat['dmax']:.2e}**, `argmax` coincidente en {repeat['argmax_match']:,} / {N_VAL:,}.",
        "",
        "## Nota sobre float16",
        "",
        "Los checkpoints usan `mixed_float16` en todas las capas salvo la `Dense` de salida (`float32`); "
        "p. ej., 430 capas en `densenet121/seed42`. "
        "La inferencia en GPU usa cuDNN con autoajuste de algoritmos, cuya selección puede variar entre "
        "procesos; con la precisión de float16 (~1e-3 relativo por operación) las probabilidades difieren "
        f"en el orden de 1e-3 a 1e-2 (Δmax observado en esta tabla: {min(dmaxes):.2e} a {max(dmaxes):.2e}) sin "
        "cambiar decisiones salvo casos frontera aislados. En el diagnóstico del 2026-10-27 sobre "
        "`mobilenetv3/seed44`: dos predicciones en procesos distintos con el mismo código difirieron en "
        "`Δmax = 1.13e-2` (1,431/1,431 `argmax` iguales); dentro de un mismo proceso, `Δmax = 0`; con "
        "`TF_DETERMINISTIC_OPS=1` y semilla fija, `Δmax = 0` también entre procesos; frente a la misma red "
        "en `float32`, `Δmax = 6.2e-2` (1,429/1,431). Por ello el Δmax no puede exigirse por debajo de "
        "1e-3 y queda como dato informativo; el criterio se fija sobre decisiones (`argmax`) y Macro-F1. "
        "La Fase E calcula el umbral con val re-predicho por la misma función que test "
        "(`phase_e/val_repredicted/`).",
        "",
        "## Historial de cambios",
        "- **2026-10-27:** Primera verificación (Adenda v3.3, punto 2) con criterio `Δmax < 1e-3`: 0/15 PASS "
        "por ruido de float16 (etiquetas OK en 15/15; `argmax` >= 1,430/1,431 en 15/15).",
        f"- **{datetime.now().strftime('%Y-%m-%d')}:** Re-verificación con el criterio corregido de la Adenda v3.4 "
        f"y el código final: {n_pass}/{len(results)} PASS.",
    ])
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    from train import _build_registry

    suite_spec = load_suite_spec("main_v1")
    suite_dir = TRAINING_DIR / "experiments" / "suite_main_v1"
    registry = _build_registry()

    results = []
    for item in build_execution_plan(suite_spec):
        arch, seed, recipe = item["arch"], int(item["seed"]), item["recipe"]
        run_dir = suite_dir / item.get("run_subdir", arch) / f"seed{seed}"
        res = verify_run(run_dir, arch, seed, recipe, registry)
        results.append(res)
        print(
            f"[{'PASS' if res['passed'] else 'FAIL'}] {res['run']:<26} argmax={res['argmax_match']}/{N_VAL} "
            f"f1 {res['saved_macro_f1']:.4f}->{res['new_macro_f1']:.4f} dmax={res['dmax']:.2e} "
            f"acc {res['saved_accuracy']:.4f}->{res['new_accuracy']:.4f} labels={'OK' if res['checks']['labels'] else 'FAIL'}",
            flush=True,
        )

    repeat = repeat_prediction_check(suite_dir, registry)
    print(
        f"[REPEAT] {repeat['run']} dos predicciones seguidas: dmax={repeat['dmax']:.2e} "
        f"argmax={repeat['argmax_match']}/{N_VAL}",
        flush=True,
    )

    out_md = REPO_ROOT / "docs" / "resultados" / "verificacion_prediccion_val.md"
    write_report(results, repeat, out_md)
    n_fail = sum(not r["passed"] for r in results)
    print(f"\n{len(results) - n_fail}/{len(results)} corridas PASS. Reporte: {out_md}", flush=True)
    return 1 if n_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
