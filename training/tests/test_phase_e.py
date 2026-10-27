"""
Pruebas en CPU para la Fase E y su Preregistro (`test_phase_e.py`, probabilidades sintéticas):
1. Guardas del tag git (`suite-main-v1-frozen` == `HEAD`), de los 15 `DONE.json`
   y de `phase_e/TEST_DONE.json` (con soporte de `--force-retest` + `--retest-reason`).
2. Regla preregistrada del umbral MEL (`compute_mel_threshold_midpoint_rule`, Adenda v3.1 Parte 2):
   - Con intervalo contiguo `[t_low, t_high]` -> punto medio redondeado a `0.01`.
   - Con un único punto `[t0, t0]` -> `t0`.
   - Sin intervalo -> usa `argmax` y marca `"gate no alcanzado"` con la frontera.
3. Composición de `ENS-9` (`{densenet121, mobilenetv3, densenet121_bilstm}` × `{42, 43, 44}`,
   modelos finales `last_model.keras`, sin TTA) y candidatos secundarios.
4. Orden estricto validación-antes-de-test: `phase_e/preregistro.json` se escribe en disco
   ANTES de invocar al evaluador de test (antes de abrir cualquier dato de test), y evaluación
   con bootstrap de 1000 muestras sobre arreglos sintéticos de test. El umbral se calcula con val
   re-predicho (`phase_e/val_repredicted/`) y se registra la referencia con `val_last_probs.npy`.
5. `--phase-e --dry-run` (`print_phase_e_dry_run`) no crea ni modifica archivos y no abre ningún `test_*`.
"""

import io
import json
import builtins
import subprocess
from pathlib import Path
import numpy as np
import pytest

from scripts.run_suite import (
    build_execution_plan,
    compute_mel_threshold_midpoint_rule,
    evaluate_candidates_on_test_arrays,
    verify_phase_e_guards,
    run_phase_e,
    print_phase_e_dry_run,
)
import scripts.run_suite as run_suite_mod


SUITE_SPEC = {
    "suite": "main_v1",
    "protocol": "grouped",
    "seeds": [42, 43, 44],
    "order": "seed_major",
    "adopted_recipes": {
        "densenet121": "pretrained_v1",
        "resnet50": "pretrained_v1",
        "mobilenetv3": "pretrained_v1",
        "densenet121_bilstm": "pretrained_v1",
        "cnn_bilstm": "scratch_v1",
    },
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

        np.save(run_dir / "val_last_probs.npy", probs)
        np.save(run_dir / "val_probs.npy", probs)
        np.save(run_dir / "val_labels.npy", y_val)
        (run_dir / "last_model.keras").write_text("dummy_ckpt", encoding="utf-8")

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


def test_mel_threshold_midpoint_rule_interval_single_point_and_no_interval():
    y_true = np.repeat(np.arange(7), 20)  # 140 muestras (20 por clase, MEL = clase 4)

    # 1. Caso con intervalo contiguo [0.15, 0.25] -> punto medio = 0.20
    probs_interval = np.full((len(y_true), 7), 0.01, dtype=np.float64)
    probs_interval[np.arange(len(y_true)), y_true] = 0.94
    mel_idx = np.where(y_true == 4)[0]
    non_mel_nv = np.where(y_true == 5)[0]
    # 8 muestras MEL con p_mel = 0.255 (si t > 0.25 caen a nv y recall MEL = 12/20 = 0.60 < 0.65)
    for i in mel_idx[:8]:
        probs_interval[i] = np.array([0.01, 0.01, 0.01, 0.01, 0.255, 0.695, 0.01])
    # 35 muestras no-MEL con p_mel = 0.145 (si t <= 0.14 pasan a MEL y la accuracy cae < 0.80)
    for i in non_mel_nv[:20]:
        probs_interval[i] = np.array([0.01, 0.01, 0.01, 0.01, 0.145, 0.805, 0.01])
    for i in np.where(y_true == 2)[0][:15]:
        probs_interval[i] = np.array([0.01, 0.01, 0.805, 0.01, 0.145, 0.01, 0.01])

    res_int = compute_mel_threshold_midpoint_rule(y_true, probs_interval, mel_idx=4)
    assert res_int["gate_passed"] is True
    assert res_int["status"] == "gate_alcanzado"
    assert res_int["decision_mode"] == "mel_threshold"
    assert res_int["interval"] == [0.15, 0.25]
    assert res_int["selected_threshold"] == 0.20

    # 2. Caso con un único punto [0.20, 0.20] -> t = 0.20
    probs_single = probs_interval.copy()
    for i in mel_idx[:8]:
        probs_single[i] = np.array([0.01, 0.01, 0.01, 0.01, 0.205, 0.745, 0.01])
    for i in non_mel_nv[:20]:
        probs_single[i] = np.array([0.01, 0.01, 0.01, 0.01, 0.195, 0.755, 0.01])
    for i in np.where(y_true == 2)[0][:15]:
        probs_single[i] = np.array([0.01, 0.01, 0.755, 0.01, 0.195, 0.01, 0.01])

    res_one = compute_mel_threshold_midpoint_rule(y_true, probs_single, mel_idx=4)
    assert res_one["gate_passed"] is True
    assert res_one["interval"] == [0.20, 0.20]
    assert res_one["selected_threshold"] == 0.20

    # 3. Caso sin intervalo -> usa argmax y marca "gate no alcanzado" con la frontera
    low_probs = np.full((len(y_true), 7), 1.0 / 7.0, dtype=np.float64)
    res_none = compute_mel_threshold_midpoint_rule(y_true, low_probs, mel_idx=4)
    assert res_none["gate_passed"] is False
    assert res_none["status"] == "gate no alcanzado"
    assert res_none["decision_mode"] == "argmax"
    assert res_none["interval"] is None
    assert res_none["selected_threshold"] is None
    assert res_none["frontier"] is not None
    assert "acc_ge_080" in res_none["frontier"]


def test_phase_e_preregistro_before_test_and_ens9_composition(tmp_path):
    repo_dir = tmp_path / "repo"
    suite_dir = tmp_path / "suite"
    _init_temp_git_repo(repo_dir, create_tag=True)
    _populate_synthetic_suite(suite_dir, n_runs=15)

    call_log = []

    def _fake_val_predict(run):
        # Simula la re-predicción de val con ruido de float16 sobre val_last_probs.npy
        noise = np.random.default_rng(run["seed"]).uniform(0.0, 1e-3, size=run["val_probs_saved"].shape)
        probs = run["val_probs_saved"] + noise
        call_log.append("val_repredicted")
        return run["val_labels"], probs / probs.sum(axis=1, keepdims=True)

    def _mock_test_evaluator(spec, s_dir, preregistro):
        # 1. Antes de evaluar test, preregistro.json YA debe existir en disco
        prereg_file = s_dir / "phase_e" / "preregistro.json"
        op_file = s_dir / "phase_e" / "mel_operating_point.json"
        assert prereg_file.exists(), "preregistro.json debe existir ANTES de abrir test"
        assert op_file.exists(), "mel_operating_point.json debe existir ANTES de abrir test"

        persisted = json.loads(prereg_file.read_text(encoding="utf-8"))
        # 2. Verificar composición de ENS-9 y reglas preregistradas
        assert "last_model.keras" in persisted["rule"]["checkpoint_policy"]
        assert persisted["rule"]["tta_enabled"] is False
        primary = persisted["primary_candidate"]
        assert primary["name"] == "ENS-9"
        assert primary["architectures"] == ["densenet121", "mobilenetv3", "densenet121_bilstm"]
        assert primary["seeds"] == [42, 43, 44]
        assert len(primary["checkpoints"]) == 9
        assert all(ckpt.endswith("last_model.keras") for ckpt in primary["checkpoints"])
        assert len(persisted["secondary_candidates"]["individual_runs"]) == 15

        # 3. Umbral calculado con val re-predicho (guardado antes de test) y referencia con val guardado
        rep_dir = s_dir / "phase_e" / "val_repredicted"
        assert len(list(rep_dir.glob("*_val_probs.npy"))) == 15
        assert (rep_dir / "val_labels.npy").exists()
        assert persisted["rule"]["threshold_source"] == "val_repredicted"
        assert primary["threshold_source"] == "val_repredicted"
        assert primary["saved_val_reference"]["source"] == "val_last_probs.npy"
        assert "interval" in primary["saved_val_reference"]
        for cand in persisted["secondary_candidates"]["individual_runs"].values():
            assert cand["threshold_source"] == "val_repredicted"
            assert "saved_val_reference" in cand

        # Evaluar sobre probabilidades sintéticas de test con evaluate_candidates_on_test_arrays
        y_test = np.repeat(np.arange(7), 10)
        probs_by_arch_seed = {}
        for item in build_execution_plan(spec):
            p = np.full((len(y_test), 7), 0.02, dtype=np.float64)
            p[np.arange(len(y_test)), y_test] = 0.88
            probs_by_arch_seed.setdefault(item["arch"], {})[int(item["seed"])] = p

        eval_res = evaluate_candidates_on_test_arrays(
            y_test=y_test,
            test_probs_by_arch_seed=probs_by_arch_seed,
            preregistro=persisted,
            suite_dir=s_dir,
            bootstrap_samples=100,
        )
        ens9_out = eval_res["primary_candidate"]
        ci = ens9_out["operating_point"]["bootstrap_ci95_full"]
        for k in ["accuracy", "balanced_accuracy", "macro_f1", "mel_sensitivity", "mel_specificity", "mel_auc"]:
            assert k in ci
        assert (s_dir / "phase_e" / "ens9_test_confusion_matrix.csv").exists()
        assert (s_dir / "phase_e" / "ens9_test_classification_report.txt").exists()
        assert "val_vs_test" in ens9_out
        call_log.append("test_evaluated")
        return eval_res

    result = run_phase_e(
        SUITE_SPEC,
        suite_dir,
        repo_root=repo_dir,
        test_evaluator_fn=_mock_test_evaluator,
        val_predict_fn=_fake_val_predict,
    )
    assert call_log == ["val_repredicted"] * 15 + ["test_evaluated"]
    assert (suite_dir / "phase_e" / "preregistro.json").exists()
    assert (suite_dir / "phase_e" / "TEST_DONE.json").exists()
    assert result["primary_candidate"] == "ENS-9"

    # Un segundo intento sin --force-retest debe fallar
    with pytest.raises(RuntimeError, match="TEST_DONE.json"):
        run_phase_e(
            SUITE_SPEC,
            suite_dir,
            repo_root=repo_dir,
            test_evaluator_fn=_mock_test_evaluator,
            val_predict_fn=_fake_val_predict,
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
            val_predict_fn=_fake_val_predict,
        )

    # Con --force-retest y --retest-reason válido se permite y queda registrado
    result_retest = run_phase_e(
        SUITE_SPEC,
        suite_dir,
        repo_root=repo_dir,
        force_retest=True,
        retest_reason="Auditoria de prueba unitaria",
        test_evaluator_fn=_mock_test_evaluator,
        val_predict_fn=_fake_val_predict,
    )
    assert result_retest["guards"]["force_retest"] is True
    assert result_retest["guards"]["retest_reason"] == "Auditoria de prueba unitaria"


def test_phase_e_dry_run_writes_nothing_and_never_opens_test(tmp_path, monkeypatch, capsys):
    repo_dir = tmp_path / "repo"
    suite_dir = tmp_path / "suite"
    _init_temp_git_repo(repo_dir, create_tag=False)
    _populate_synthetic_suite(suite_dir, n_runs=15)
    # Señuelos de test: el dry-run no debe abrirlos
    for item in build_execution_plan(SUITE_SPEC):
        run_dir = suite_dir / item["arch"] / f"seed{item['seed']}"
        np.save(run_dir / "test_last_probs.npy", np.zeros((3, 7)))
        np.save(run_dir / "test_labels.npy", np.zeros(3, dtype=int))

    def _snapshot(root: Path) -> dict:
        return {
            str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if ".git" not in p.parts
        }

    before = _snapshot(tmp_path)

    opened = []
    real_builtin_open, real_io_open = builtins.open, io.open

    def _recording_open(real):
        def _open(file, mode="r", *args, **kwargs):
            opened.append((str(file), mode))
            return real(file, mode, *args, **kwargs)
        return _open

    monkeypatch.setattr(builtins, "open", _recording_open(real_builtin_open))
    monkeypatch.setattr(io, "open", _recording_open(real_io_open))

    def _forbidden(*args, **kwargs):
        raise AssertionError("El dry-run no debe predecir ni evaluar")

    monkeypatch.setattr(run_suite_mod, "predict_last_model_on_split", _forbidden)
    monkeypatch.setattr(run_suite_mod, "_evaluate_suite_on_real_test", _forbidden)
    monkeypatch.setattr(run_suite_mod, "repredict_val_for_phase_e", _forbidden)

    result = print_phase_e_dry_run(SUITE_SPEC, suite_dir, repo_root=repo_dir)
    monkeypatch.undo()
    out = capsys.readouterr().out

    # 1. Ningún archivo creado ni modificado (ni phase_e/)
    assert _snapshot(tmp_path) == before
    assert not (suite_dir / "phase_e").exists()

    # 2. Ningún test_* abierto y ninguna apertura en modo escritura dentro de tmp_path
    tmp_opened = [(f, m) for f, m in opened if str(tmp_path) in f]
    assert not [f for f, _ in tmp_opened if Path(f).name.startswith("test_")]
    assert not [f for f, m in tmp_opened if any(c in m for c in "wax+")]
    # Sí leyó val_last_probs.npy (t provisional)
    assert any(Path(f).name == "val_last_probs.npy" for f, _ in tmp_opened)

    # 3. Contenido impreso
    assert "NO existe" in out
    assert "DONE.json                     : 15/15" in out
    assert "phase_e/TEST_DONE.json        : no existe" in out
    assert out.count("last_model.keras  existe: sí") == 9
    assert "TTA           : desactivado" in out
    assert "PROVISIONAL" in out
    assert "ens_all_5" in out and "ens_4_pretrained" in out
    pos = [out.index(s) for s in ("preregistro.json (+", "2. test:", "TEST_DONE.json\n")]
    assert pos == sorted(pos)
    assert result["guards"]["tag_exists"] is False
