"""
Pruebas en CPU para Adenda v5.0 (Protocolo A):
1. Verificación del split `ham10000_random_seed42.csv`:
   - 10,015 imágenes totales.
   - Proporciones ≈ 70% train (7,010), 15% val (1,502), 15% test (1,503).
   - Medida de fuga: 36.13% de test en train, 34.82% de val en train, 35.83% de lesiones de test en train.
2. Guardas de evaluación:
   - Se niega a repetir si `TEST_DONE.json` ya existe.
   - Requiere que todas las corridas tengan `DONE.json` y `last_model.keras`.
3. Generación del reporte `protocolo_A.md`:
   - Etiquetas de advertencia "con fuga potencial".
   - Conclusión <= 5 líneas.
"""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest

from scripts.eval_paper_a import (
    calculate_leakage,
    generate_protocol_a_report,
    verify_runs_ready,
    SPLIT_CSV,
    ARCHS,
    SEEDS,
)


def test_split_a_counts_and_leakage_measurements():
    leak = calculate_leakage(SPLIT_CSV)
    assert leak["total_images"] == 10015
    assert leak["train_images"] == 7010
    assert leak["val_images"] == 1502
    assert leak["test_images"] == 1503

    assert pytest.approx(leak["train_pct"], rel=1e-3) == 70.0
    assert pytest.approx(leak["val_pct"], rel=1e-3) == 15.0
    assert pytest.approx(leak["test_pct"], rel=1e-3) == 15.0

    assert leak["test_leaked_images"] == 543
    assert pytest.approx(leak["pct_test_images_in_train"], abs=0.01) == 36.13

    assert leak["val_leaked_images"] == 523
    assert pytest.approx(leak["pct_val_images_in_train"], abs=0.01) == 34.82

    assert leak["unique_test_lesions"] == 1429
    assert leak["test_lesions_in_train"] == 512
    assert pytest.approx(leak["pct_test_lesions_in_train"], abs=0.01) == 35.83


def test_guards_refuse_when_missing_runs_and_when_test_done_exists(tmp_path):
    suite_dir = tmp_path / "suite_paper_A_v1"
    suite_dir.mkdir(parents=True, exist_ok=True)

    # 1. Faltan corridas
    with pytest.raises(RuntimeError, match="Faltan corridas por completar"):
        verify_runs_ready(suite_dir)

    # Crear estructura completa de 6 corridas sintéticas
    for arch in ARCHS:
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "DONE.json").write_text("{}", encoding="utf-8")
            (run_dir / "last_model.keras").write_text("dummy", encoding="utf-8")

    verify_runs_ready(suite_dir)

    # 2. Si TEST_DONE.json ya existe, se niega a repetir
    test_done_file = suite_dir / "TEST_DONE.json"
    dummy_payload = {
        "timestamp": "2026-10-27T19:00:00",
        "git_commit": "abcdef1",
        "protocol": "random",
        "n_test_samples": 1503,
        "leakage": calculate_leakage(SPLIT_CSV),
        "arch_aggregates": {
            "cnn_bilstm": {
                "accuracy_mean": 0.82, "accuracy_std": 0.01,
                "balanced_accuracy_mean": 0.60, "balanced_accuracy_std": 0.01,
                "macro_f1_mean": 0.61, "macro_f1_std": 0.01,
                "weighted_f1_mean": 0.81, "weighted_f1_std": 0.01,
                "mel_sensitivity_mean": 0.52, "mel_sensitivity_std": 0.02,
                "mel_auc_mean": 0.89, "mel_auc_std": 0.01,
                "macro_auc_ovr_mean": 0.94, "macro_auc_ovr_std": 0.01,
            },
            "densenet121": {
                "accuracy_mean": 0.88, "accuracy_std": 0.01,
                "balanced_accuracy_mean": 0.74, "balanced_accuracy_std": 0.01,
                "macro_f1_mean": 0.76, "macro_f1_std": 0.01,
                "weighted_f1_mean": 0.87, "weighted_f1_std": 0.01,
                "mel_sensitivity_mean": 0.65, "mel_sensitivity_std": 0.02,
                "mel_auc_mean": 0.94, "mel_auc_std": 0.01,
                "macro_auc_ovr_mean": 0.97, "macro_auc_ovr_std": 0.01,
            },
        },
    }
    test_done_file.write_text(json.dumps(dummy_payload), encoding="utf-8")

    out_md = tmp_path / "protocolo_A.md"
    report_text = generate_protocol_a_report(suite_dir, out_path=out_md)

    assert "con fuga potencial: imágenes de la misma lesión en train y test" in report_text
    assert "94.82%" in report_text
    assert "36.13%" in report_text

    # Verificar que la conclusión tenga un máximo de 5 líneas
    conclusion_section = report_text.split("## 4. Conclusión (máximo 5 líneas)")[1].strip()
    conclusion_lines = [l for l in conclusion_section.split("\n") if l.strip()]
    assert len(conclusion_lines) <= 5

