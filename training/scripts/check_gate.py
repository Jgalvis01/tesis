"""
Evalúa cada criterio del gate de validación por separado y reporta cada fallo (Fase B11).

Umbrales oficiales inmutables (§2):
- accuracy >= 0.80
- balanced_accuracy >= 0.65
- macro_f1 >= 0.65
- mel_recall >= 0.65
"""

import argparse
import json
import sys
from pathlib import Path

THRESHOLDS = {
    "accuracy": 0.80,
    "balanced_accuracy": 0.65,
    "macro_f1": 0.65,
    "mel_recall": 0.65,
}


def evaluate_gate(summary: dict, thresholds: dict | None = None) -> dict:
    """Evalúa cada criterio individualmente y retorna el detalle de aciertos/fallos."""
    thresholds = thresholds or THRESHOLDS
    values = {
        "accuracy": summary.get("accuracy"),
        "balanced_accuracy": summary.get("balanced_accuracy", summary.get("val_bal_acc")),
        "macro_f1": summary.get(
            "macro_f1",
            summary.get("val_macro_f1", summary.get("macro_avg", {}).get("f1_score")),
        ),
        "mel_recall": summary.get(
            "mel_recall",
            summary.get("val_mel_recall", summary.get("recall_melanoma", summary.get("mel_sensitivity"))),
        ),
    }

    criteria = {}
    failures = []
    for key, threshold in thresholds.items():
        val = values.get(key)
        passed = val is not None and float(val) >= float(threshold)
        criteria[key] = {
            "value": float(val) if val is not None else None,
            "threshold": float(threshold),
            "passed": bool(passed),
        }
        if not passed:
            failures.append(f"{key}={val!r} < {threshold}")

    return {
        "passed": len(failures) == 0,
        "criteria": criteria,
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verifica los 4 criterios del gate.")
    parser.add_argument("experiment_dir", help="Directorio del experimento o ruta al JSON")
    args = parser.parse_args()

    target = Path(args.experiment_dir)
    if target.is_file():
        path = target
    else:
        path = target / "summary.json"
        if not path.exists():
            path = target / "evaluation_summary.json"
    if not path.exists():
        print(f"Missing summary: {path}", file=sys.stderr)
        return 1

    summary = json.loads(path.read_text(encoding="utf-8"))
    result = evaluate_gate(summary)
    for key, info in result["criteria"].items():
        status = "PASS" if info["passed"] else "FAIL"
        print(f"[{status}] {key}: {info['value']} (threshold >= {info['threshold']})")

    if not result["passed"]:
        print("GATE FAIL")
        for failure in result["failures"]:
            print(f"- {failure}")
        return 1

    print("GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
