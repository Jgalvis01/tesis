"""
Pruebas en CPU de la Fase E2 (Adenda v7.0) con probabilidades sintéticas:
- `select_architecture`: ganador claro, empate resuelto por AUC MEL, empate de AUC MEL (< 0.005)
  resuelto por parámetros, filtro de brecha y análisis de sensibilidad.
- `deployable_seed`: mediana con 3 valores; empates por semilla menor.
- `fit_temperature`: no cambia argmax; AUC MEL invariante en el caso binario; T ≈ 1 si ya está calibrado.
- `operating_points`: intervalo contiguo, intervalo que toca 0.01, sin intervalo, alta sensibilidad y Youden.
- Guardas de test (tag = HEAD, preregistro existente e idéntico al del tag, TEST_DONE.json).
- Orden: `preregistro.json` existe antes de cualquier lectura de test.
"""

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import scripts.phase_e2 as pe2
from scripts.phase_e2 import (
    MEL_IDX,
    apply_mel_threshold,
    apply_temperature,
    decision_metrics,
    deployable_seed,
    fit_temperature,
    mel_auc,
    operating_points,
    probs_to_log,
    select_architecture,
    verify_test_guards,
)


# ---------------------------------------------------------------------------------------------
# select_architecture
# ---------------------------------------------------------------------------------------------
def _vm(f1, acc_gap=0.10, auc=0.90, params=1_000_000):
    f1 = list(f1)
    return {
        "macro_f1": f1,
        "accuracy": [v + acc_gap for v in f1],
        "mel_auc": [auc] * len(f1),
        "total_params": params,
    }


def test_select_clear_winner():
    vm = {
        "a": _vm([0.80, 0.801, 0.799], auc=0.85, params=5),
        "b": _vm([0.70, 0.701, 0.699], auc=0.95, params=1),
        "c": _vm([0.72, 0.721, 0.719], auc=0.95, params=1),
    }
    s = select_architecture(vm)
    assert s["delta"] == pytest.approx(0.001)
    assert s["tied"] == ["a"]
    assert s["winner"] == "a"
    assert s["reason"] == "unica_dentro_del_margen"


def test_select_tie_resolved_by_mel_auc():
    vm = {
        "a": _vm([0.750, 0.760, 0.740], auc=0.890, params=1),
        "b": _vm([0.745, 0.755, 0.735], auc=0.905, params=9),
        "c": _vm([0.700, 0.705, 0.695], auc=0.990, params=1),
    }
    s = select_architecture(vm)
    # δ = sqrt(mean([1e-4, 1e-4, 2.5e-5])) ≈ 0.0091; b está a 0.005 de a; c a 0.05 -> fuera
    assert s["tied"] == ["a", "b"]
    assert s["winner"] == "b"
    assert s["reason"] == "mayor_auc_mel"
    assert s["tiebreak"]["auc_mel_diff_top2"] == pytest.approx(0.015)


def test_select_mel_auc_tie_resolved_by_params():
    vm = {
        "a": _vm([0.750, 0.760, 0.740], auc=0.903, params=20_000_000),
        "b": _vm([0.745, 0.755, 0.735], auc=0.900, params=3_000_000),
        "c": _vm([0.600, 0.605, 0.595], auc=0.999, params=1),
    }
    s = select_architecture(vm)
    assert s["tied"] == ["a", "b"]
    assert s["winner"] == "b"
    assert s["reason"] == "empate_auc_mel_menos_parametros"


def test_select_gap_filter_and_sensitivity():
    vm = {
        "a": _vm([0.760, 0.770, 0.750], acc_gap=0.20, auc=0.95, params=1),   # descartada por brecha
        "b": _vm([0.740, 0.742, 0.738], auc=0.90, params=5),
        "c": _vm([0.725, 0.727, 0.723], auc=0.93, params=2),
    }
    s = select_architecture(vm)
    assert s["discarded_by_gap"] == ["a"]
    assert "a" not in s["tied"]
    assert s["winner"] == "b"  # δ ≈ 0.0065 -> c (a 0.015) queda fuera
    sens = s["sensitivity"]
    assert sens["macro_f1_puro"]["winner"] == "a"          # sin filtro ni margen
    assert sens["margen_fijo_0.02"]["tied"] == ["b", "c"]
    assert sens["margen_fijo_0.02"]["winner"] == "c"       # mayor AUC MEL (0.93 vs 0.90)
    assert sens["margen_delta"]["winner"] == s["winner"]


# ---------------------------------------------------------------------------------------------
# deployable_seed
# ---------------------------------------------------------------------------------------------
def test_deployable_seed_median():
    assert deployable_seed({42: 0.75, 43: 0.72, 44: 0.73}) == 44
    assert deployable_seed({42: 0.70, 43: 0.80, 44: 0.75}) == 44
    assert deployable_seed({42: 0.73, 43: 0.75, 44: 0.71}) == 42


def test_deployable_seed_ties_lowest_seed():
    assert deployable_seed({42: 0.80, 43: 0.70, 44: 0.70}) == 43
    assert deployable_seed({42: 0.70, 43: 0.70, 44: 0.70}) == 42
    assert deployable_seed({44: 0.72, 43: 0.72, 42: 0.60}) == 43


# ---------------------------------------------------------------------------------------------
# fit_temperature
# ---------------------------------------------------------------------------------------------
def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def test_temperature_preserves_argmax_and_overconfident_gets_T_gt_1():
    rng = np.random.default_rng(0)
    n, k = 3000, 7
    logits = rng.normal(0, 1.0, size=(n, k))
    p_true = _softmax(logits)
    y = np.array([rng.choice(k, p=row) for row in p_true])
    p_over = _softmax(logits * 3.0)                 # sobreconfiado -> T ≈ 3
    T = fit_temperature(probs_to_log(p_over), y)
    assert 2.4 < T < 3.6
    pc = apply_temperature(p_over, T)
    assert np.array_equal(np.argmax(pc, 1), np.argmax(p_over, 1))
    assert np.allclose(pc.sum(1), 1.0)


def test_temperature_equals_logit_scaling():
    rng = np.random.default_rng(1)
    z = rng.normal(0, 2, size=(50, 7))
    p = _softmax(z)
    for T in (0.5, 1.0, 2.7):
        assert np.allclose(apply_temperature(p, T), _softmax(z / T), atol=1e-10)


def test_temperature_preserves_mel_auc_binary():
    rng = np.random.default_rng(2)
    n = 2000
    z = rng.normal(0, 1.5, size=(n, 2))
    p = _softmax(z)
    y = np.array([rng.choice(2, p=row) for row in p])
    T = fit_temperature(probs_to_log(p), y)
    pc = apply_temperature(p, T)
    assert np.array_equal(np.argmax(pc, 1), np.argmax(p, 1))
    assert mel_auc(y, pc, mel_idx=1) == pytest.approx(mel_auc(y, p, mel_idx=1), abs=1e-12)


def test_temperature_calibrated_is_near_one():
    rng = np.random.default_rng(3)
    n, k = 20000, 7
    p = _softmax(rng.normal(0, 1.2, size=(n, k)))
    y = np.array([rng.choice(k, p=row) for row in p])
    T = fit_temperature(probs_to_log(p), y)
    assert abs(T - 1.0) < 0.05


def test_temperature_respects_bounds():
    p = np.tile([[0.9, 0.1]], (10, 1))
    y = np.ones(10, dtype=int)   # todo mal -> T quiere crecer sin límite
    T = fit_temperature(probs_to_log(p), y)
    assert 0.05 <= T <= 20.0
    assert T > 19.0


# ---------------------------------------------------------------------------------------------
# operating_points
# ---------------------------------------------------------------------------------------------
def _toy_problem(p_mel_pos, p_mel_neg, n_other=900):
    """
    Problema de 7 clases donde las clases distintas de MEL se aciertan siempre por argmax del resto.
    `p_mel_pos` / `p_mel_neg`: p_mel de los MEL reales y de los no-MEL que compiten con MEL.
    """
    rows, ys = [], []

    def row(true_cls, pm):
        r = np.full(7, (1 - pm) * 0.02)
        r[MEL_IDX] = pm
        other = true_cls if true_cls != MEL_IDX else 5
        r[other] += 1 - r.sum()
        return r

    for pm in p_mel_pos:
        rows.append(row(MEL_IDX, pm)); ys.append(MEL_IDX)
    for pm in p_mel_neg:
        rows.append(row(5, pm)); ys.append(5)
    others = [0, 1, 2, 3, 6]
    for i in range(n_other):
        c = others[i % len(others)]
        rows.append(row(c, 0.001)); ys.append(c)
    return np.asarray(rows), np.asarray(ys)


def test_operating_points_contiguous_interval():
    # 100 MEL con p_mel uniforme en [0.10, 0.60); 300 nv con p_mel uniforme en [0.0, 0.30):
    # con t bajo fallan accuracy (falsos MEL); con t alto falla la sensibilidad MEL.
    pos = np.linspace(0.10, 0.599, 100)
    neg = np.linspace(0.0, 0.299, 300)
    probs, y = _toy_problem(pos, neg)
    op = operating_points(probs, y)
    bal = op["equilibrado"]
    assert bal["status"] == "intervalo"
    lo, hi = bal["interval"]
    assert lo > 0.01 and not bal["touches_lower_bound"]
    assert bal["t"] == pytest.approx(round((lo + hi) / 2 + 1e-9, 2))
    for r in op["sweep_table"]:
        assert r["passes_gate"] == (lo - 1e-9 <= r["t"] <= hi + 1e-9)
    m = bal["metrics"]
    assert m["mel_sensitivity"] >= 0.65 and m["accuracy"] >= 0.80


def test_operating_points_interval_touching_lower_bound():
    pos = np.linspace(0.02, 0.30, 100)       # sensibilidad cae rápido
    neg = np.zeros(100)
    probs, y = _toy_problem(pos, neg)
    op = operating_points(probs, y)
    bal = op["equilibrado"]
    assert bal["status"] == "intervalo"
    assert bal["interval"][0] == pytest.approx(0.01)
    assert bal["touches_lower_bound"] is True


def test_operating_points_no_interval():
    pos = np.linspace(0.0, 0.05, 100)         # MEL indistinguible -> sens baja en casi toda la rejilla
    neg = np.linspace(0.0, 0.99, 400)
    probs, y = _toy_problem(pos, neg, n_other=100)
    op = operating_points(probs, y)
    bal = op["equilibrado"]
    assert bal["status"] == "sin_intervalo"
    assert bal["decision"] == "argmax" and bal["t"] is None
    assert "frontier" in bal and bal["frontier"]["failing_at_max_criteria"]
    assert bal["metrics"] == op["argmax_metrics"]


def test_operating_points_high_sensitivity_and_youden():
    rng = np.random.default_rng(5)
    pos = rng.uniform(0.05, 0.9, 150)
    neg = rng.uniform(0.0, 0.4, 300)
    probs, y = _toy_problem(pos, neg)
    op = operating_points(probs, y)
    hs = op["alta_sensibilidad"]
    assert hs["status"] == "alcanzado"
    assert hs["metrics"]["mel_sensitivity"] >= 0.80
    t_next = round(hs["t"] + 0.01, 2)
    if t_next <= 0.60:
        sens_next = decision_metrics(y, apply_mel_threshold(probs, t_next))["mel_sensitivity"]
        assert sens_next < 0.80
    # Youden: J máximo en la rejilla fina, comprobado por fuerza bruta
    yd = op["youden"]
    best = -1
    for t in np.round(np.arange(1, 1000) / 1000, 3):
        pred = probs[:, MEL_IDX] >= t
        sens = np.mean(pred[y == MEL_IDX]); spec = 1 - np.mean(pred[y != MEL_IDX])
        best = max(best, sens + spec - 1)
    assert yd["J"] == pytest.approx(best)
    m = yd["metrics"]
    assert m["mel_sensitivity"] + m["mel_specificity"] - 1 == pytest.approx(best)


def test_operating_points_high_sensitivity_not_reached():
    pos = np.full(100, 0.005)                 # p_mel < 0.01 -> nunca se predice MEL en la rejilla
    neg = np.zeros(100)
    probs, y = _toy_problem(pos, neg)
    op = operating_points(probs, y)
    assert op["alta_sensibilidad"]["status"] == "no_alcanzado"
    assert op["alta_sensibilidad"]["t"] is None


# ---------------------------------------------------------------------------------------------
# Guardas y orden (repositorio git temporal + suite sintética)
# ---------------------------------------------------------------------------------------------
TAG = "suite-main-v2-frozen-test"
DOCS_REL = "docs/fase_e2/preregistro.json"


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


def _init_repo(repo: Path):
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init")
    _git(repo, "config", "user.email", "t@example.com")
    _git(repo, "config", "user.name", "T")
    # En Windows, core.autocrlf=true (valor habitual) guardaría el preregistro con LF mientras el archivo en disco
    # tiene CRLF, y la comparación byte a byte de la guarda fallaría solo por los finales de línea.
    _git(repo, "config", "core.autocrlf", "false")
    (repo / "README.md").write_text("x\n")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")


def _synthetic_runs(base: Path, n=140):
    rng = np.random.default_rng(7)
    y = np.repeat(np.arange(7), n // 7)
    runs = []
    for a_i, arch in enumerate(pe2.ARCHS):
        for seed in pe2.SEEDS:
            rd = base / arch / f"seed{seed}"
            rd.mkdir(parents=True)
            p = np.full((len(y), 7), 0.03)
            p[np.arange(len(y)), y] = 0.80 + 0.02 * a_i
            p += rng.uniform(0, 0.05, p.shape)
            p /= p.sum(1, keepdims=True)
            np.save(rd / "val_last_probs.npy", p)
            np.save(rd / "val_labels.npy", y)
            (rd / "last_model.keras").write_text(f"ckpt {arch} {seed}")
            (rd / "DONE.json").write_text(json.dumps({
                "recipe": pe2.RECIPE, "total_params": 1_000_000 * (a_i + 1),
                "sec_per_epoch": 10.0, "split_hash": "x",
            }))
            runs.append({"arch": arch, "seed": seed, "key": f"{arch}/seed{seed}", "run_dir": rd})
    return runs, y


def _val_fn(run):
    rd = Path(run["run_dir"])
    return np.load(rd / "val_labels.npy"), np.load(rd / "val_last_probs.npy")


def _fake_test(runs, y_test):
    rng = np.random.default_rng(11)
    probs = {}
    for r in runs:
        p = np.full((len(y_test), 7), 0.04)
        p[np.arange(len(y_test)), y_test] = 0.7
        p += rng.uniform(0, 0.1, p.shape)
        probs[r["key"]] = p / p.sum(1, keepdims=True)
    return probs


@pytest.fixture
def env(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    _init_repo(repo)
    phase = tmp_path / "phase_e2"
    docs = repo / "docs" / "fase_e2"
    runs, y = _synthetic_runs(tmp_path / "exp")
    split = tmp_path / "split.csv"
    split.write_text("image_id,split\nA,test\n")
    # Prohibido abrir cualquier dato de test durante el preregistro
    import scripts.run_suite as rs
    monkeypatch.setattr(rs, "predict_last_model_on_split",
                        lambda *a, **k: (_ for _ in ()).throw(AssertionError("test abierto")))
    return {"repo": repo, "phase": phase, "docs": docs, "runs": runs, "y": y, "split": split}


def _preregister(env):
    return pe2.run_preregistration(
        runs=env["runs"], phase_dir=env["phase"], docs_dir=env["docs"], repo_root=env["repo"], tag=TAG,
        val_predict_fn=_val_fn, split_csv=env["split"], n_expected=None, min_agree=len(env["y"]),
    )


def _freeze(env):
    _git(env["repo"], "add", "docs")
    _git(env["repo"], "commit", "-m", "prereg")
    _git(env["repo"], "tag", TAG)


def _run_test(env, predict_fn, **kw):
    y_test = np.repeat(np.arange(7), 30)
    ids = [f"ISIC_{i:07d}" for i in range(len(y_test))]
    return pe2.run_test_stage(
        runs=env["runs"], phase_dir=env["phase"], docs_dir=env["docs"], repo_root=env["repo"], tag=TAG,
        test_predict_fn=predict_fn, test_frames_fn=lambda: (ids, y_test, {"n_loader": len(ids)}),
        n_boot=20, docs_prereg_rel=DOCS_REL, **kw,
    ), y_test


def _guards(env, **kw):
    return verify_test_guards(env["phase"], env["repo"], TAG, docs_prereg_rel=DOCS_REL, **kw)


def test_guard_refuses_without_tag(env):
    _preregister(env)
    with pytest.raises(RuntimeError, match="no existe el tag"):
        _guards(env)


def test_guard_refuses_tag_not_head(env):
    _preregister(env)
    _freeze(env)
    (env["repo"] / "README.md").write_text("y\n")
    _git(env["repo"], "commit", "-am", "after tag")
    with pytest.raises(RuntimeError, match="no apunta a HEAD"):
        _guards(env)


def test_guard_refuses_without_preregistro(env):
    (env["docs"]).mkdir(parents=True)
    (env["docs"] / "preregistro.json").write_text("{}")
    _freeze(env)
    with pytest.raises(RuntimeError, match="no existe phase_e2/preregistro.json"):
        _guards(env)


def test_guard_refuses_modified_preregistro(env):
    _preregister(env)
    _freeze(env)
    p = env["phase"] / "preregistro.json"
    p.write_text(p.read_text() + " ")
    with pytest.raises(RuntimeError, match="no es idéntico"):
        _guards(env)


def test_guard_refuses_test_done_unless_forced(env):
    _preregister(env)
    _freeze(env)
    (env["phase"] / "TEST_DONE.json").write_text("{}")
    with pytest.raises(RuntimeError, match="TEST_DONE"):
        _guards(env)
    with pytest.raises(RuntimeError, match="TEST_DONE"):
        _guards(env, force_retest=True, retest_reason="  ")
    st = _guards(env, force_retest=True, retest_reason="motivo")
    assert st["force_retest"] is True and st["retest_reason"] == "motivo"


def test_preregister_refuses_after_tag_or_test_done(env):
    _preregister(env)
    _freeze(env)
    with pytest.raises(RuntimeError, match="ya existe"):
        _preregister(env)


def test_order_preregistro_before_any_test_read(env):
    calls = []

    def predict_fn(run):
        raise AssertionError("no debería abrirse test")

    # Sin preregistro ni tag: se niega y no abre test
    with pytest.raises(RuntimeError):
        _run_test(env, predict_fn)

    _preregister(env)
    _freeze(env)
    prereg_path = env["phase"] / "preregistro.json"
    test_probs = None

    def predict_fn_ok(run):
        assert prereg_path.exists(), "test abierto antes de preregistro.json"
        calls.append(run["key"])
        return y_test_ref, test_probs[run["key"]]

    y_test_ref = np.repeat(np.arange(7), 30)
    test_probs = _fake_test(env["runs"], y_test_ref)
    res, _ = _run_test(env, predict_fn_ok)
    assert len(calls) == 9
    done = json.loads((env["phase"] / "TEST_DONE.json").read_text())
    assert done["tag"] == TAG and done["force_retest"] is False
    for r in env["runs"]:
        d = env["phase"] / "test" / f"{r['arch']}_seed{r['seed']}"
        assert (d / "test_probs.npy").exists() and (d / "test_labels.npy").exists()
        assert len(json.loads((d / "test_image_ids.json").read_text())) == len(y_test_ref)
    dep = res["deployable"]
    assert dep["key"] == json.loads(prereg_path.read_text())["deployable"]["key"]
    assert set(dep["bootstrap"]["ci95"]) >= {"argmax", "youden"}

    # Segunda ejecución: rechazada
    with pytest.raises(RuntimeError, match="TEST_DONE"):
        _run_test(env, predict_fn)


def test_preregistro_content(env):
    p = _preregister(env)
    assert p["test_use"]["use_number"] == 2
    assert p["selection"]["winner"] in pe2.ARCHS
    assert p["deployable"]["arch"] == p["selection"]["winner"]
    assert set(p["calibration"]) == {r["key"] for r in env["runs"]}
    for k, c in p["calibration"].items():
        assert c["argmax_unchanged"] == c["n"]
    for k, op in p["operating_points"].items():
        assert set(op) >= {"equilibrado", "alta_sensibilidad", "youden"}
    assert (env["docs"] / "preregistro.json").read_bytes() == (env["phase"] / "preregistro.json").read_bytes()
    assert len(p["split"]["sha256"]) == 64
