"""
Pruebas en CPU para Adenda v5.0 (Protocolo A), sin TensorFlow ni inferencia:
1. Split `ham10000_random_seed42.csv`: tamaños y medida de fuga (global y en melanoma).
2. Guardas: corridas completas; se niega a repetir test si existe `TEST_DONE.json`;
   no abre test sin `VAL_REPREDICT_CHECK.json` aprobado.
3. Métricas y desglose por fuga sobre datos sintéticos (mismo orden por `test_image_ids.json`).
4. Informe: etiqueta "con fuga potencial", cifras del paper, conclusión <= 5 líneas.
"""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import eval_paper_a as ea
from scripts.eval_paper_a import (
    ARCHS,
    SEEDS,
    SPLIT_CSV,
    aggregate,
    calculate_leakage,
    compute_metrics,
    evaluate_test_a_once,
    leakage_breakdown,
    render_report,
    verify_runs_ready,
)


def test_split_a_counts_and_leakage_measurements():
    leak = calculate_leakage(SPLIT_CSV)
    assert (leak["total_images"], leak["train_images"], leak["val_images"], leak["test_images"]) == (
        10015, 7010, 1502, 1503)
    assert leak["test_leaked_images"] == 543
    assert leak["pct_test_images_in_train"] == pytest.approx(36.13, abs=0.01)
    assert leak["val_leaked_images"] == 523
    assert leak["pct_val_images_in_train"] == pytest.approx(34.82, abs=0.01)
    assert (leak["test_lesions_in_train"], leak["unique_test_lesions"]) == (512, 1429)
    assert (leak["val_mel_leaked_images"], leak["val_mel_images"]) == (111, 167)
    assert leak["pct_val_mel_in_train"] == pytest.approx(66.47, abs=0.01)
    assert (leak["test_mel_leaked_images"], leak["test_mel_images"]) == (106, 167)
    assert leak["pct_test_mel_in_train"] == pytest.approx(63.47, abs=0.01)


def _fake_runs(suite_dir):
    for arch in ARCHS:
        for seed in SEEDS:
            run_dir = suite_dir / arch / f"seed{seed}"
            run_dir.mkdir(parents=True, exist_ok=True)
            (run_dir / "DONE.json").write_text("{}", encoding="utf-8")
            (run_dir / "last_model.keras").write_text("dummy", encoding="utf-8")


def test_guards(tmp_path):
    suite_dir = tmp_path / "suite_paper_A_v1"
    suite_dir.mkdir()
    with pytest.raises(RuntimeError, match="Faltan corridas"):
        verify_runs_ready(suite_dir)
    _fake_runs(suite_dir)
    verify_runs_ready(suite_dir)

    # Sin verificación de val aprobada no se abre test
    with pytest.raises(RuntimeError, match="re-predicción de val"):
        evaluate_test_a_once(suite_dir)
    (suite_dir / "VAL_REPREDICT_CHECK.json").write_text(json.dumps({"all_passed": False}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="re-predicción de val"):
        evaluate_test_a_once(suite_dir)

    # Si TEST_DONE.json existe, se niega a repetir
    (suite_dir / "TEST_DONE.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="ya fue evaluado"):
        evaluate_test_a_once(suite_dir)


def test_compute_metrics_and_aggregate():
    y = np.array([4, 4, 5, 5, 0])
    probs = np.eye(7)[[4, 5, 5, 5, 0]] * 0.9 + 0.1 / 7
    m = compute_metrics(y, probs)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["mel_sensitivity"] == pytest.approx(0.5)
    assert m["n_mel"] == 2
    agg = aggregate([m, m, m])
    assert agg["accuracy_mean"] == pytest.approx(0.8) and agg["accuracy_std"] == pytest.approx(0.0, abs=1e-12)


def test_leakage_breakdown_uses_saved_image_order(tmp_path):
    split = pd.read_csv(SPLIT_CSV)
    train_lesions = set(split.loc[split["split"] == "train", "lesion_id"])
    test = split[split["split"] == "test"].sample(frac=1.0, random_state=0)  # orden arbitrario
    ids = test["image_id"].tolist()
    labels = test["dx"].map({c: i for i, c in enumerate(ea.CLASS_ORDER)}).to_numpy()
    leaked = test["lesion_id"].isin(train_lesions).to_numpy()
    # Modelo sintético: acierta solo en imágenes con fuga
    pred = np.where(leaked, labels, (labels + 1) % 7)
    probs = np.eye(7)[pred] * 0.9 + 0.1 / 7
    suite_dir = tmp_path / "suite"
    for arch in ARCHS:
        for seed in SEEDS:
            rd = suite_dir / arch / f"seed{seed}"
            rd.mkdir(parents=True)
            np.save(rd / "test_probs.npy", probs)
            np.save(rd / "test_labels.npy", labels)
            (rd / "test_image_ids.json").write_text(json.dumps(ids), encoding="utf-8")
    bd = leakage_breakdown(suite_dir)
    for arch in ARCHS:
        assert bd[arch]["leaked"]["accuracy_mean"] == pytest.approx(1.0)
        assert bd[arch]["clean"]["accuracy_mean"] == pytest.approx(0.0)
        assert bd[arch]["leaked"]["n"] == 543
        assert bd[arch]["clean"]["n"] == 1503 - 543


def _agg(v):
    d = {f"{k}_mean": v for k in ea.METRIC_KEYS}
    d.update({f"{k}_std": 0.01 for k in ea.METRIC_KEYS})
    d.update({"n": 100, "n_mel": 10})
    return d


def test_report_labels_and_conclusion():
    data = {
        "test_done": {
            "timestamp": "2026-11-03T18:00:00", "git_commit": "abcdef1", "n_test_samples": 1503,
            "leakage": calculate_leakage(SPLIT_CSV),
            "arch_aggregates": {a: _agg(0.85) for a in ARCHS},
        },
        "val_check": {"runs": {f"{a}/seed{s}": {"passed": True, "argmax_match": 1502, "dmax_prob_info": 0.001,
                                                "macro_f1_saved": 0.7, "macro_f1_repredicted": 0.7}
                               for a in ARCHS for s in SEEDS}},
        "val_a": {a: _agg(0.8) for a in ARCHS},
        "val_b": {a: _agg(0.75) for a in ARCHS},
        "test_b": ea.PROTOCOL_B_TEST,
        "breakdown": {a: {"all": _agg(0.85), "leaked": _agg(0.9), "clean": _agg(0.8),
                          "per_class": {sub: {c: {"n": 10, "recall_mean": 0.5} for c in ea.CLASS_ORDER}
                                        for sub in ("leaked", "clean")}}
                      for a in ARCHS},
    }
    # Patrón observado: accuracy menor en (b) pese a mejores métricas por clase
    for a in ARCHS:
        data["breakdown"][a]["leaked"]["accuracy_mean"] = 0.7
    text = render_report(data)
    assert "con fuga potencial" in text
    assert "94.82%" in text and "93.35%" in text
    assert "36.1%" in text and "34.8%" in text and "66.5%" in text and "63.5%" in text
    section = text.split("## 6. Conclusión")[1].split("## Artefactos")[0]
    assert 0 < len([l for l in section.splitlines() if l.strip()]) <= 5
    # Toda fila de Protocolo A en tablas lleva la etiqueta
    for line in text.splitlines():
        if line.startswith("| `") and "| A" in line:
            assert "con fuga potencial" in line
