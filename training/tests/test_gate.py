"""
Pruebas para B11 (`test_gate.py`):
`check_gate.py` evalúa cada criterio por separado (`accuracy >= 0.80`, `balanced_accuracy >= 0.65`,
`macro_f1 >= 0.65`, `mel_recall >= 0.65`) y reporta cada fallo individualmente.
"""

import json
import subprocess
import sys
from pathlib import Path

from scripts.check_gate import evaluate_gate, THRESHOLDS


def test_gate_thresholds_are_exact():
    assert THRESHOLDS == {
        "accuracy": 0.80,
        "balanced_accuracy": 0.65,
        "macro_f1": 0.65,
        "mel_recall": 0.65,
    }


def test_evaluate_gate_passes_when_all_criteria_met():
    summary = {
        "accuracy": 0.81,
        "balanced_accuracy": 0.68,
        "macro_f1": 0.68,
        "mel_recall": 0.66,
    }
    res = evaluate_gate(summary)
    assert res["passed"] is True
    assert res["failures"] == []
    assert all(c["passed"] for c in res["criteria"].values())


def test_evaluate_gate_reports_each_individual_failure(tmp_path):
    summary = {
        "accuracy": 0.79,          # falla (< 0.80)
        "balanced_accuracy": 0.66, # pasa
        "macro_f1": 0.64,          # falla (< 0.65)
        "mel_recall": 0.50,        # falla (< 0.65)
    }
    res = evaluate_gate(summary)
    assert res["passed"] is False
    assert res["criteria"]["accuracy"]["passed"] is False
    assert res["criteria"]["balanced_accuracy"]["passed"] is True
    assert res["criteria"]["macro_f1"]["passed"] is False
    assert res["criteria"]["mel_recall"]["passed"] is False
    assert len(res["failures"]) == 3

    # Verificar CLI check_gate.py
    (tmp_path / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "scripts" / "check_gate.py"
    proc = subprocess.run(
        [sys.executable, str(script), str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 1
    assert "GATE FAIL" in proc.stdout
    assert "accuracy=0.79 < 0.8" in proc.stdout
    assert "macro_f1=0.64 < 0.65" in proc.stdout
    assert "mel_recall=0.5 < 0.65" in proc.stdout

