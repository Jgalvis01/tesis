"""
Pruebas en CPU para la Fase E (`test_phase_e.py`, probabilidades sintéticas):
1. Las guardas del tag git (`suite-main-v1-frozen` == `HEAD`), de los 15 `DONE.json`
   y de `phase_e/TEST_DONE.json` (con soporte de `--force-retest` + `--retest-reason`).
2. El orden estricto validación-antes-de-test (`mel_operating_point.json` se escribe
   antes de invocar al evaluador de test).
3. La selección del umbral de operación MEL sobre validación y el reporte de frontera
   cuando ningún umbral supera simultáneamente los 4 criterios del gate.
"""

import json
import subprocess
from pathlib import Path
import numpy as np
import pytest

from src.evaluation.metrics import sweep_mel_operating_point
from scripts.run_suite import (
    build_execution_plan,
    verify_phase_e_guards,
    run_phase_e,
)


SUITE_SPEC = {
    "suite": "main_v1",
    "protocol": "grouped",
    "seeds": [42, 43, 44],
    "order": "seed_major",
    "runs": [
        {"arch": "densenet121", "recipe": "pretrained_v1"},
        {"arch": "resnet50", "recipe": "pretrained_v1"},
        {"arch": "mobilenetv3", "recipe": "pretrained_v1"},
        {"arch": "densenet121_bilstm", "recipe": "pretrained_v1"},
        {"arch": "cnn_bilstm", "recipe": "scratch_v1"},
    ],
}


def _init_temp_git_repo(repo_dir: Path, create_tag: bool = True, advance_head_after_tag: bool = False):
    repo_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repo_dir, check=True)
    subprocess.run(["git", "config", "user.name", "Test User"], cwd=repo_dir, check=True)
    (repo_dir / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True)
    subprocess.run(["git", "commit", "-m", "chore: initial"], cwd=repo_dir, check=True, capture_output=True)
    if create_tag:
        subprocess.run(["git", "tag", "suite-main-v1-frozen"], cwd=repo_dir, check=True)
    if advance_head_after_tag:
        (repo_dir / "README.md").write_text("second\n", encoding="utf-8")
        subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True)
        subprocess.run(["git", "commit", "-m", "chore: post-tag"], cwd=repo_dir, check=True, capture_output=True)


def _populate_synthetic_suite(suite_dir: Path, n_runs: int = 15):
    rng = np.random.default_rng(42)
    plan = build_execution_plan(SUITE_SPEC)
    y_val = np.repeat(np.arange(7), 20)

    for idx, item in enumerate(plan[:n_runs]):
        arch = item["arch"]
        seed = item["seed"]
        run_dir = suite_dir / arch / f"seed{seed}"
        run_dir.mkdir(parents=True, exist_ok=True)

        probs = np.full((len(y_val), 7), 0.02, dtype=np.float64)
        probs[np.arange(len(y_val)), y_val] = 0.88
        probs += rng.uniform(0.0, 0.02, size=probs.shape)
        probs /= probs.sum(axis=1, keepdims=True)

        np.save(run_dir / "val_probs.npy", probs)
        np.save(run_dir / "val_labels.npy", y_val)

        base_f1 = 0.72 + (0.03 if arch == "densenet121" else 0.0)
        done = {
            "arch": arch,
            "seed": seed,
            "recipe": item["recipe"],
            "protocol": "grouped",
            "total_params": 7_301_703 if arch != "cnn_bilstm" else 2_982_343,
            "trainable_params": 7_134_407,
            "sec_per_epoch": 6.5,
            "val_last_epoch": {
                "accuracy": 0.83,
                "balanced_accuracy": 0.72,
                "macro_f1": base_f1,
                "mel_recall": 0.68,
                "mel_auc": 0.94,
                "macro_auc_ovr": 0.96,
            },
            "val_best_ckpt": {
                "accuracy": 0.84,
                "balanced_accuracy": 0.73,
                "macro_f1": base_f1 + 0.01,
                "mel_recall": 0.70,
                "mel_auc": 0.95,
                "macro_auc_ovr": 0.96,
            },
        }
        (run_dir / "DONE.json").write_text(json.dumps(done), encoding="utf-8")


def test_phase_e_guards_tag_missing_or_not_head_and_missing_done(tmp_path):
    repo_no_tag = tmp_path / "repo_no_tag"
    suite_dir = tmp_path / "suite"
    _init_temp_git_repo(repo_no_tag, create_tag=False)
    _populate_synthetic_suite(suite_dir, n_runs=15)

    # 1. Sin tag suite-main-v1-frozen -> falla
    with pytest.raises(RuntimeError, match="no existe el tag git"):
        verify_phase_e_guards(SUITE_SPEC, suite_dir, repo_root=repo_no_tag)

    # 2. Tag existe pero no apunta a HEAD -> falla
    repo_stale_tag = tmp_path / "repo_stale"
    _init_temp_git_repo(repo_stale_tag, create_tag=True, advance_head_after_tag=True)
    with pytest.raises(RuntimeError, match="no apunta al HEAD actual"):
        verify_phase_e_guards(SUITE_SPEC, suite_dir, repo_root=repo_stale_tag)

    # 3. Tag válido en HEAD pero faltan DONE.json (ej. solo 14 de 15) -> falla
    repo_ok = tmp_path / "repo_ok"
    suite_incomplete = tmp_path / "suite_incomplete"
    _init_temp_git_repo(repo_ok, create_tag=True)
    _populate_synthetic_suite(suite_incomplete, n_runs=14)
    with pytest.raises(RuntimeError, match="faltan 1 archivos DONE.json"):
        verify_phase_e_guards(SUITE_SPEC, suite_incomplete, repo_root=repo_ok)


def test_phase_e_val_before_test_order_and_test_done_guard(tmp_path):
    repo_dir = tmp_path / "repo"
    suite_dir = tmp_path / "suite"
    _init_temp_git_repo(repo_dir, create_tag=True)
    _populate_synthetic_suite(suite_dir, n_runs=15)

    call_log = []

    def _mock_test_evaluator(spec, s_dir, val_stage):
        # Cuando se invoca el evaluador de test, mel_operating_point.json YA debe existir en disco
        op_file = s_dir / "phase_e" / "mel_operating_point.json"
        assert op_file.exists(), "mel_operating_point.json debe existir ANTES de abrir test"
        persisted = json.loads(op_file.read_text(encoding="utf-8"))
        assert persisted["winner"]["winner_arch"] == "densenet121"
        assert len(persisted["runs"]) == 15
        call_log.append("test_evaluated")
        return {"mock_test": True}

    result = run_phase_e(
        SUITE_SPEC,
        suite_dir,
        repo_root=repo_dir,
        test_evaluator_fn=_mock_test_evaluator,
    )
    assert call_log == ["test_evaluated"]
    assert (suite_dir / "phase_e" / "TEST_DONE.json").exists()
    assert result["winner"]["winner_arch"] == "densenet121"

    # Un segundo intento sin --force-retest debe fallar
    with pytest.raises(RuntimeError, match="TEST_DONE.json"):
        run_phase_e(
            SUITE_SPEC,
            suite_dir,
            repo_root=repo_dir,
            test_evaluator_fn=_mock_test_evaluator,
        )

    # Con --force-retest pero sin --retest-reason también debe fallar
    with pytest.raises(RuntimeError, match="retest-reason"):
        run_phase_e(
            SUITE_SPEC,
            suite_dir,
            repo_root=repo_dir,
            force_retest=True,
            retest_reason="",
            test_evaluator_fn=_mock_test_evaluator,
        )

    # Con --force-retest y --retest-reason válido se permite y queda registrado
    result_retest = run_phase_e(
        SUITE_SPEC,
        suite_dir,
        repo_root=repo_dir,
        force_retest=True,
        retest_reason="Auditoria de prueba unitaria",
        test_evaluator_fn=_mock_test_evaluator,
    )
    assert result_retest["guards"]["force_retest"] is True
    assert result_retest["guards"]["retest_reason"] == "Auditoria de prueba unitaria"


def test_mel_operating_point_threshold_selection_and_frontier():
    # Caso A: existe un umbral t que cumple los 4 criterios del gate y maximiza Macro-F1
    y_true = np.repeat(np.arange(7), 20)
    probs = np.full((len(y_true), 7), 0.03, dtype=np.float64)
    probs[np.arange(len(y_true)), y_true] = 0.82
    # Para la mitad de los casos de MEL (clase 4), poner probabilidad moderada (0.28)
    mel_indices = np.where(y_true == 4)[0]
    for idx in mel_indices[:10]:
        probs[idx] = np.array([0.04, 0.04, 0.04, 0.04, 0.28, 0.52, 0.04])

    res = sweep_mel_operating_point(y_true, probs, mel_idx=4)
    assert res["gate_passed"] is True
    assert res["selected"]["passes_gate"] is True
    assert 0.05 <= res["selected"]["threshold"] <= 0.28
    assert res["selected"]["mel_recall"] >= 0.65
    assert res["selected"]["accuracy"] >= 0.80

    # Caso B: ningún umbral alcanza el gate -> reporta la frontera sin alterar umbrales
    low_probs = np.full((len(y_true), 7), 1.0 / 7.0, dtype=np.float64)
    res_fail = sweep_mel_operating_point(y_true, low_probs, mel_idx=4)
    assert res_fail["gate_passed"] is False
    assert "acc_ge_080" in res_fail["frontier"]
    assert "acc_ge_078" in res_fail["frontier"]

