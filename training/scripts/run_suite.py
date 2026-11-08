"""
Orquestador de la suite experimental multi-semilla (`main_v1`) — Fases D y E.

Comportamiento (Fase D):
- Ejecución secuencial con archivo de bloqueo (`fcntl.flock` en POSIX; `msvcrt.locking` en Windows).
- Se niega a entrenar sin GPU salvo `--allow-cpu`.
- Escribe en `experiments/suite_<name>/<arch>/seed<N>/`:
  `run_config.json`, logs CSV, `best_model.keras`, `last_model.keras`,
  `val_probs.npy` (mejor checkpoint), `val_last_probs.npy` (última época),
  `val_labels.npy`, `val_summary_best.json`, `val_summary_last.json` y `DONE.json`.
- NUNCA toca ni evalúa el conjunto de test durante Fase D.
- `--dry-run` imprime commit git, versiones de TF/Keras/Python, el plan de 15 corridas y tiempo estimado.
- `--report` genera `suite_summary.csv` y `docs/resultados/suite_main_v1.md`.

Comportamiento (Fase E — `--phase-e`):
1. Verifica guardas: tag git `suite-main-v1-frozen` == `HEAD`, 15 `DONE.json` presentes,
   y ausencia de `phase_e/TEST_DONE.json` (salvo `--force-retest --retest-reason`).
2. ANTES de abrir `test` (`last_model.keras`, sin TTA):
   - Re-predice val con `predict_last_model_on_split` (misma función que test) y lo guarda en
     `phase_e/val_repredicted/`.
   - Construye ENS-9 y los candidatos secundarios y calcula el intervalo y `t` de MEL por la regla
     del punto medio sobre val re-predicho; registra como referencia el resultado con `val_last_probs.npy`.
   - Persiste `phase_e/preregistro.json` (y `phase_e/mel_operating_point.json`).
3. Evalúa `test` una sola vez y escribe `phase_e/TEST_DONE.json`.

`--phase-e --dry-run` imprime guardas, ENS-9, secundarios y el `t` provisional (con `val_last_probs.npy`)
sin escribir nada ni abrir test.
"""

import os
import sys
import copy
import json
import time
import shutil
import inspect
import argparse
import traceback
import subprocess
from datetime import datetime
from pathlib import Path

try:  # POSIX (laboratorio, Linux)
    import fcntl
except ImportError:  # Windows: fcntl no existe; se usa msvcrt para el mismo lock exclusivo
    fcntl = None
    import msvcrt


def _try_lock(lock_file) -> bool:
    """Lock exclusivo y no bloqueante del archivo de la suite. False si otra instancia ya lo tiene."""
    if fcntl is not None:
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            return False
    try:
        msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        return True
    except OSError:
        return False


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

import yaml
import numpy as np
import pandas as pd


def _get_git_head(repo_root: Path = REPO_ROOT) -> str:
    res = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=repo_root, capture_output=True, text=True, check=False
    )
    return res.stdout.strip() if res.returncode == 0 else "unknown"


def _get_tag_commit(tag_name: str, repo_root: Path = REPO_ROOT) -> str | None:
    res = subprocess.run(
        ["git", "rev-parse", f"{tag_name}^{{commit}}"],
        cwd=repo_root, capture_output=True, text=True, check=False
    )
    if res.returncode != 0 or not res.stdout.strip():
        return None
    return res.stdout.strip()


def load_suite_spec(suite_name_or_path: str) -> dict:
    p = Path(suite_name_or_path)
    if not p.exists():
        p = TRAINING_DIR / "config" / "suites" / f"{suite_name_or_path}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"No se encontró la suite: {suite_name_or_path}")
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def load_recipe_config(recipe_name: str) -> dict:
    p = TRAINING_DIR / "config" / "recipes" / f"{recipe_name}.yaml"
    if not p.exists():
        raise FileNotFoundError(f"No se encontró la receta: {p}")
    cfg = yaml.safe_load(p.read_text(encoding="utf-8"))
    cfg["recipe_name"] = recipe_name
    return cfg


def build_execution_plan(suite_spec: dict) -> list[dict]:
    seeds = [int(s) for s in suite_spec.get("seeds", [42, 43, 44])]
    runs = suite_spec.get("runs", [])
    order = suite_spec.get("order", "seed_major")
    protocol = suite_spec.get("protocol", "grouped")
    split_csv = suite_spec.get("split_csv")

    arch_counts = {}
    for item in runs:
        arch_counts[item["arch"]] = arch_counts.get(item["arch"], 0) + 1

    def _make_entry(item: dict, seed: int) -> dict:
        arch = item["arch"]
        recipe = item["recipe"]
        run_subdir = item.get("name") or (recipe if arch_counts.get(arch, 1) > 1 else arch)
        return {
            "arch": arch,
            "recipe": recipe,
            "seed": seed,
            "protocol": protocol,
            "split_csv": split_csv,
            "run_subdir": run_subdir,
        }

    plan = []
    if order == "seed_major":
        for seed in seeds:
            for item in runs:
                plan.append(_make_entry(item, seed))
    else:
        for item in runs:
            for seed in seeds:
                plan.append(_make_entry(item, seed))
    return plan


def print_dry_run(suite_spec: dict, plan: list[dict]) -> None:
    import tensorflow as tf
    commit = _get_git_head()
    print("=" * 72)
    print(f"DRY RUN — Suite: {suite_spec.get('suite', 'main_v1')}")
    print("=" * 72)
    print(f"Git commit : {commit}")
    print(f"Python     : {sys.version.split()[0]}")
    print(f"TensorFlow : {tf.__version__}")
    print(f"Keras      : {tf.keras.__version__}")
    print(f"Protocolo  : {suite_spec.get('protocol', 'grouped')}")
    print(f"Orden      : {suite_spec.get('order', 'seed_major')}")
    print(f"Total runs : {len(plan)}")
    print("-" * 72)
    for idx, item in enumerate(plan, 1):
        subdir = item.get("run_subdir", item["arch"])
        print(
            f"  [{idx:02d}/{len(plan):02d}] arch={item['arch']:<20} "
            f"seed={item['seed']}  recipe={item['recipe']}  "
            f"-> experiments/suite_{suite_spec['suite']}/{subdir}/seed{item['seed']}/"
        )
    print("-" * 72)
    suite_name = suite_spec.get("suite", "main_v1")
    if suite_name == "main_v2_screen":
        print(
            f"Tiempo estimado total en RTX A4000 ({len(plan)} corridas a 384x384, batch_size=32): "
            "~65 - 85 minutos (~1.1 - 1.4 horas)"
        )
    else:
        print(f"Tiempo estimado total en RTX A4000 ({len(plan)} corridas): ~3.0 - 4.0 horas")
    print("=" * 72)


def _merge_phase_logs(run_dir: Path) -> pd.DataFrame:
    frames = []
    for phase_name in ("phase1", "phase2"):
        log_file = run_dir / f"{phase_name}_training_log.csv"
        if not log_file.exists():
            log_file = run_dir.parent / f"{run_dir.name}_{phase_name}" / "training_log.csv"
        if log_file.exists() and log_file.stat().st_size > 0:
            df = pd.read_csv(log_file)
            df.insert(0, "phase", phase_name)
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    merged = pd.concat(frames, ignore_index=True)
    merged.to_csv(run_dir / "training_log.csv", index=False)
    return merged


def execute_single_run(
    suite_dir: Path,
    item: dict,
    epochs_override: int | None = None,
) -> dict:
    import tensorflow as tf
    from train import (
        _build_registry,
        _prepare_phase1_callbacks_conf,
        _prepare_phase2_callbacks_conf,
    )
    from src.data.dataset_loader import DatasetLoader
    from src.data.class_weights import compute_weights
    from src.training.trainer import (
        Trainer,
        SparseClassRecall,
        count_trainable_params,
        count_total_params,
    )
    from src.training.callbacks import build_callbacks, save_run_config
    from src.evaluation.metrics import compute_metrics_from_arrays, _collect_predictions
    from src.utils.gpu import setup_gpu
    from src.utils.seeds import fix_seeds
    from src.utils.hashing import compute_file_hash

    arch = item["arch"]
    recipe_name = item["recipe"]
    seed = int(item["seed"])
    protocol = item["protocol"]
    run_subdir = item.get("run_subdir", arch)

    run_dir = suite_dir / run_subdir / f"seed{seed}"
    done_file = run_dir / "DONE.json"
    if done_file.exists():
        print(f"[SKIP] {run_subdir} seed{seed} ya cuenta con DONE.json", flush=True)
        return json.loads(done_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    fix_seeds(seed)

    config = load_recipe_config(recipe_name)
    config["architecture"] = arch
    config["seed"] = seed
    config["verbose"] = 2
    config["experiments_dir"] = str(suite_dir / run_subdir)

    split_conf = config.setdefault("split", {})
    split_conf["protocol"] = protocol
    if item.get("split_csv"):
        split_csv_rel = item["split_csv"]
    elif protocol:
        split_csv_rel = f"splits/ham10000_{protocol}_seed42.csv"
    else:
        split_csv_rel = split_conf.get("csv", f"splits/ham10000_{protocol}_seed42.csv")
    split_csv_path = (TRAINING_DIR / split_csv_rel).resolve()
    split_conf["csv"] = str(split_csv_path)

    # Resolver rutas de datos relativas a TRAINING_DIR
    config["data_dir"] = str((TRAINING_DIR / config["data_dir"]).resolve())
    config["metadata_csv"] = str((TRAINING_DIR / config["metadata_csv"]).resolve())

    if epochs_override is not None:
        if "phase1" in config:
            config["phase1"]["epochs"] = min(int(config["phase1"].get("epochs", 15)), int(epochs_override))
        if "phase2" in config:
            config["phase2"]["epochs"] = int(epochs_override)
            config["phase2"]["min_epochs"] = 0
            config["phase2"]["start_from_epoch"] = 0
        if "scratch" in config:
            config["scratch"]["epochs"] = int(epochs_override)
            config["scratch"]["min_epochs"] = 0
            config["scratch"]["start_from_epoch"] = 0

    hw_info = setup_gpu(config)
    registry = _build_registry()
    builder = registry.get(arch)
    preprocess_fn = builder.get_preprocess_fn()

    # NOTA: En Fase D solo usamos train_ds y val_ds; test_ds no se itera ni evalúa jamás.
    loader = DatasetLoader(config, preprocess_fn)
    train_ds, val_ds, _ = loader.build()

    n_classes = loader.get_n_classes()
    mel_index = loader.mel_class_index
    y_train = loader.get_train_labels()
    weight_cfg = config.get("class_weights", {})
    weight_mode = weight_cfg.get("mode", "sqrt_balanced") if isinstance(weight_cfg, dict) else "sqrt_balanced"
    class_weight_dict = compute_weights(y_train, weight_mode)

    input_shape = loader.input_shape
    config["input_shape"] = list(input_shape)
    build_kwargs = {"n_clinical": 0} if "n_clinical" in inspect.signature(builder.build).parameters else {}
    model = builder.build(input_shape, n_classes, **build_kwargs)
    base_model = builder.get_base_model(model)

    run_id = f"seed{seed}"
    split_hash = compute_file_hash(split_csv_path)
    y_val_raw = np.concatenate([batch[1].numpy() for batch in val_ds])
    y_val = (
        np.argmax(y_val_raw, axis=-1).astype(np.int32)
        if y_val_raw.ndim == 2
        else y_val_raw.astype(np.int32)
    )
    np.save(run_dir / "val_labels.npy", y_val)

    callbacks_conf = config.get("callbacks", {})
    is_scratch = base_model is None
    cb_p1_conf = _prepare_phase1_callbacks_conf(callbacks_conf, config, is_scratch=is_scratch)
    cb_p2_conf = _prepare_phase2_callbacks_conf(callbacks_conf, config)

    p1_rel_id = f"{run_id}/phase1"
    p2_rel_id = f"{run_id}/phase2"

    callbacks_p1 = build_callbacks(
        cb_p1_conf, p1_rel_id, experiments_dir=str(suite_dir / run_subdir),
        val_ds=val_ds, y_val=y_val, mel_idx=mel_index
    )
    callbacks_p2 = build_callbacks(
        cb_p2_conf, p2_rel_id, experiments_dir=str(suite_dir / run_subdir),
        val_ds=val_ds, y_val=y_val, mel_idx=mel_index
    )

    t_start = time.perf_counter()
    print(
        f"\n{'='*72}\n[START] arch={arch} | seed={seed} | recipe={recipe_name} "
        f"| input={input_shape[0]} | batch_size={config.get('batch_size', 32)} "
        f"| {datetime.now().isoformat(timespec='seconds')}\n{'='*72}",
        flush=True,
    )

    trainer = Trainer(model, base_model, config, builder)
    try:
        histories = trainer.train(
            train_ds, val_ds,
            callbacks_phase1=callbacks_p1,
            callbacks_phase2=callbacks_p2,
            class_weight_dict=class_weight_dict,
            mel_class_index=mel_index,
        )
    except Exception as exc:
        err_msg = str(exc).lower()
        is_oom = isinstance(exc, tf.errors.ResourceExhaustedError) or (
            "oom" in err_msg or "resourceexhausted" in err_msg or "out of memory" in err_msg
        )
        if is_oom and int(config.get("batch_size", 32)) > 16:
            print(
                f"[OOM FALLBACK] {arch} dio OOM con batch_size={config.get('batch_size')}; "
                "reintentando con batch_size=16 (registrado en run_config.json)...",
                flush=True,
            )
            tf.keras.backend.clear_session()
            fix_seeds(seed)
            config["oom_fallback_from_batch_size"] = int(config.get("batch_size", 32))
            config["batch_size"] = 16
            loader = DatasetLoader(config, preprocess_fn)
            train_ds, val_ds, _ = loader.build()
            model = builder.build(input_shape, n_classes, **build_kwargs)
            base_model = builder.get_base_model(model)
            callbacks_p1 = build_callbacks(
                cb_p1_conf, p1_rel_id, experiments_dir=str(suite_dir / run_subdir),
                val_ds=val_ds, y_val=y_val, mel_idx=mel_index
            )
            callbacks_p2 = build_callbacks(
                cb_p2_conf, p2_rel_id, experiments_dir=str(suite_dir / run_subdir),
                val_ds=val_ds, y_val=y_val, mel_idx=mel_index
            )
            t_start = time.perf_counter()
            trainer = Trainer(model, base_model, config, builder)
            histories = trainer.train(
                train_ds, val_ds,
                callbacks_phase1=callbacks_p1,
                callbacks_phase2=callbacks_p2,
                class_weight_dict=class_weight_dict,
                mel_class_index=mel_index,
            )
        else:
            raise
    elapsed_total = time.perf_counter() - t_start

    # Copiar logs por fase a nombres planos y fusionar en training_log.csv
    for ph in ("phase1", "phase2"):
        ph_log = run_dir / ph / "training_log.csv"
        if ph_log.exists():
            shutil.copy2(ph_log, run_dir / f"{ph}_training_log.csv")
    merged_log = _merge_phase_logs(run_dir)

    final_phase = "phase2" if histories.get("phase2") is not None else "phase1"
    final_hist = histories[final_phase].history

    # 1. Guardar predicciones de validación de la ÚLTIMA época
    # Nota: DelayedEarlyStopping tiene restore_best_weights=True, por lo que para capturar
    # exactamente las probabilidades de la última época usamos `last_probabilities` registrado
    # por ValMacroMetrics en la última época antes de restore_best_weights.
    active_cbs = callbacks_p2 if final_phase == "phase2" else callbacks_p1
    val_metric_cb = next((c for c in active_cbs if hasattr(c, "last_probabilities")), None)
    if val_metric_cb is not None and getattr(val_metric_cb, "last_weights", None) is not None:
        model.set_weights(val_metric_cb.last_weights)
    model.save(run_dir / "last_model.keras")
    if val_metric_cb is not None and val_metric_cb.last_probabilities is not None:
        val_last_probs = np.asarray(val_metric_cb.last_probabilities)
    else:
        _, val_last_probs = _collect_predictions(model, val_ds, tta=False)
    np.save(run_dir / "val_last_probs.npy", val_last_probs)

    val_summary_last, _, _, _ = compute_metrics_from_arrays(
        y_true=y_val,
        probabilities=val_last_probs,
        label_map=loader.label_map,
        mel_class_index=mel_index,
        bootstrap_samples=200,
        seed=seed,
    )
    (run_dir / "val_summary_last.json").write_text(
        json.dumps(val_summary_last, indent=2), encoding="utf-8"
    )

    # 2. Cargar el MEJOR checkpoint de la última fase y guardar `best_model.keras` y `val_probs.npy`
    phase_best_ckpt = run_dir / final_phase / "best_model.keras"
    top_best_ckpt = run_dir / "best_model.keras"
    if phase_best_ckpt.exists():
        shutil.copy2(phase_best_ckpt, top_best_ckpt)
        best_model = tf.keras.models.load_model(
            top_best_ckpt,
            custom_objects={"SparseClassRecall": SparseClassRecall},
        )
    else:
        model.save(top_best_ckpt)
        best_model = model

    _, val_best_probs = _collect_predictions(best_model, val_ds, tta=False)
    np.save(run_dir / "val_probs.npy", val_best_probs)

    val_summary_best, report_best, cm_best, norm_cm_best = compute_metrics_from_arrays(
        y_true=y_val,
        probabilities=val_best_probs,
        label_map=loader.label_map,
        mel_class_index=mel_index,
        bootstrap_samples=200,
        seed=seed,
    )
    (run_dir / "val_summary_best.json").write_text(
        json.dumps(val_summary_best, indent=2), encoding="utf-8"
    )
    (run_dir / "val_classification_report.txt").write_text(report_best, encoding="utf-8")
    np.savetxt(run_dir / "val_confusion_matrix.csv", cm_best, fmt="%d", delimiter=",")
    np.savetxt(run_dir / "val_confusion_matrix_normalized.csv", norm_cm_best, delimiter=",")

    sec_per_epoch = float(
        merged_log["sec_per_epoch"].mean()
        if not merged_log.empty and "sec_per_epoch" in merged_log.columns
        else elapsed_total / max(len(merged_log), 1)
    )

    total_params = count_total_params(model)
    trainable_params = count_trainable_params(model)

    save_run_config(
        config,
        run_id=f"{run_subdir}/seed{seed}",
        experiments_dir=str(suite_dir),
        label_map=loader.label_map,
        hw_info=hw_info,
        metadata={
            "protocol": protocol,
            "split_hash": split_hash,
            "recipe": recipe_name,
            "seed": seed,
            "total_params": total_params,
            "trainable_params": trainable_params,
            "checkpoint_path": str((run_dir / "last_model.keras").resolve()),
            "best_checkpoint_path": str(top_best_ckpt.resolve()),
            "sec_per_epoch": sec_per_epoch,
            "elapsed_sec": elapsed_total,
        },
    )

    done_payload = {
        "arch": arch,
        "run_subdir": run_subdir,
        "seed": seed,
        "recipe": recipe_name,
        "protocol": protocol,
        "completed_at": datetime.now().isoformat(),
        "git_commit": _get_git_head(),
        "split_hash": split_hash,
        "checkpoint_path": str((run_dir / "last_model.keras").resolve()),
        "best_checkpoint_path": str(top_best_ckpt.resolve()),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "sec_per_epoch": sec_per_epoch,
        "elapsed_sec": elapsed_total,
        "val_last_epoch": {
            "accuracy": val_summary_last["accuracy"],
            "balanced_accuracy": val_summary_last["balanced_accuracy"],
            "macro_f1": val_summary_last["macro_f1"],
            "mel_recall": val_summary_last["recall_melanoma"],
            "mel_auc": val_summary_last["mel_auc"],
            "macro_auc_ovr": val_summary_last["macro_auc_ovr"],
        },
        "val_best_ckpt": {
            "accuracy": val_summary_best["accuracy"],
            "balanced_accuracy": val_summary_best["balanced_accuracy"],
            "macro_f1": val_summary_best["macro_f1"],
            "mel_recall": val_summary_best["recall_melanoma"],
            "mel_auc": val_summary_best["mel_auc"],
            "macro_auc_ovr": val_summary_best["macro_auc_ovr"],
        },
    }
    done_file.write_text(json.dumps(done_payload, indent=2), encoding="utf-8")
    print(
        f"[DONE] {arch} seed{seed} ({elapsed_total:.1f}s, {sec_per_epoch:.2f}s/ep) | "
        f"val_last: acc={val_summary_last['accuracy']:.4f}, bal={val_summary_last['balanced_accuracy']:.4f}, "
        f"f1={val_summary_last['macro_f1']:.4f}, mel={val_summary_last['recall_melanoma']:.4f} | "
        f"val_best: acc={val_summary_best['accuracy']:.4f}, f1={val_summary_best['macro_f1']:.4f}",
        flush=True,
    )
    return done_payload


def generate_validation_report(
    suite_spec: dict,
    suite_dir: Path,
    report_md_path: Path | None = None,
) -> pd.DataFrame:
    from scripts.check_gate import evaluate_gate
    from src.evaluation.metrics import sweep_mel_operating_point

    plan = build_execution_plan(suite_spec)
    records = []
    for item in plan:
        arch = item["arch"]
        seed = int(item["seed"])
        run_subdir = item.get("run_subdir", arch)
        run_dir = suite_dir / run_subdir / f"seed{seed}"
        done_file = run_dir / "DONE.json"
        if not done_file.exists():
            continue
        done = json.loads(done_file.read_text(encoding="utf-8"))
        last_m = done["val_last_epoch"]
        best_m = done["val_best_ckpt"]

        # Verificar punto de operación MEL en validación si existen val_probs.npy y val_labels.npy
        op_mel_recall = best_m["mel_recall"]
        op_passes_gate = False
        val_probs_path = run_dir / "val_probs.npy"
        val_labels_path = run_dir / "val_labels.npy"
        if val_probs_path.exists() and val_labels_path.exists():
            vp = np.load(val_probs_path)
            vl = np.load(val_labels_path)
            sweep_res = sweep_mel_operating_point(vl, vp, mel_idx=4)
            op_mel_recall = sweep_res["selected"]["mel_recall"]
            op_passes_gate = sweep_res["gate_passed"]

        gate_argmax = evaluate_gate({
            "accuracy": best_m["accuracy"],
            "balanced_accuracy": best_m["balanced_accuracy"],
            "macro_f1": best_m["macro_f1"],
            "mel_recall": op_mel_recall,
        })

        records.append({
            "arch": arch,
            "recipe": done["recipe"],
            "seed": seed,
            "total_params": done["total_params"],
            "trainable_params": done["trainable_params"],
            "sec_per_epoch": done["sec_per_epoch"],
            "last_accuracy": last_m["accuracy"],
            "last_balanced_accuracy": last_m["balanced_accuracy"],
            "last_macro_f1": last_m["macro_f1"],
            "last_mel_recall": last_m["mel_recall"],
            "last_mel_auc": last_m["mel_auc"],
            "last_macro_auc_ovr": last_m["macro_auc_ovr"],
            "best_accuracy": best_m["accuracy"],
            "best_balanced_accuracy": best_m["balanced_accuracy"],
            "best_macro_f1": best_m["macro_f1"],
            "best_mel_recall": best_m["mel_recall"],
            "best_mel_auc": best_m["mel_auc"],
            "best_macro_auc_ovr": best_m["macro_auc_ovr"],
            "op_mel_recall": op_mel_recall,
            "gate_passed": bool(gate_argmax["passed"] and op_passes_gate),
        })

    df = pd.DataFrame(records)
    csv_path = suite_dir / "suite_summary.csv"
    df.to_csv(csv_path, index=False)

    if report_md_path is None:
        suite_id = suite_spec.get("suite", "main_v1")
        if suite_id == "main_v1":
            report_md_path = REPO_ROOT / "docs" / "resultados" / f"suite_{suite_id}.md"
        else:
            report_md_path = suite_dir / "suite_summary.md"
    report_md_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Resultados de la Suite `{suite_spec.get('suite', 'main_v1')}` — Resumen de Validación (Fase D)",
        "",
        f"- **Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Commit Git:** `{_get_git_head()}`",
        f"- **Protocolo:** `{suite_spec.get('protocol', 'grouped')}` (`ham10000_{suite_spec.get('protocol', 'grouped')}_seed42.csv`)",
        f"- **Corridas completadas:** `{len(df)} / {len(plan)}`",
        "- **Estado del conjunto de test:** **INTACTO (no evaluado en Fase D)**.",
        "",
    ]

    if not df.empty:
        lines.extend([
            "## 1. Métricas en Validación — Última Época (`argmax` puro, media ± std entre semillas)",
            "",
            "| Arquitectura | Receta | Parámetros | s/época | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        run_groups = [(r["arch"], r["recipe"]) for r in suite_spec.get("runs", [])]
        for arch, recipe in run_groups:
            sub = df[(df["arch"] == arch) & (df["recipe"] == recipe)]
            if sub.empty:
                continue
            params = int(sub["total_params"].iloc[0])
            sec = f"{sub['sec_per_epoch'].mean():.1f} ± {sub['sec_per_epoch'].std(ddof=0):.1f}"
            lines.append(
                f"| `{arch}` | `{recipe}` | {params:,} | {sec} | "
                f"{sub['last_accuracy'].mean():.4f} ± {sub['last_accuracy'].std(ddof=0):.4f} | "
                f"{sub['last_balanced_accuracy'].mean():.4f} ± {sub['last_balanced_accuracy'].std(ddof=0):.4f} | "
                f"{sub['last_macro_f1'].mean():.4f} ± {sub['last_macro_f1'].std(ddof=0):.4f} | "
                f"{sub['last_mel_recall'].mean():.4f} ± {sub['last_mel_recall'].std(ddof=0):.4f} | "
                f"{sub['last_mel_auc'].mean():.4f} ± {sub['last_mel_auc'].std(ddof=0):.4f} | "
                f"{sub['last_macro_auc_ovr'].mean():.4f} ± {sub['last_macro_auc_ovr'].std(ddof=0):.4f} |"
            )

        lines.extend([
            "",
            "## 2. Métricas en Validación — Mejor Checkpoint (`argmax` puro + Gate, media ± std)",
            "",
            "| Arquitectura | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | Sens. MEL (Pto. Op.) | AUC MEL | AUC Macro OvR | Gate (val) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for arch, recipe in run_groups:
            sub = df[(df["arch"] == arch) & (df["recipe"] == recipe)]
            if sub.empty:
                continue
            n_pass = int(sub["gate_passed"].sum())
            gate_str = f"PASS ({n_pass}/{len(sub)})" if n_pass == len(sub) else f"FAIL ({n_pass}/{len(sub)})"
            label_col = f"`{arch}` (`{recipe}`)" if len(set(a for a, _ in run_groups)) < len(run_groups) else f"`{arch}`"
            lines.append(
                f"| {label_col} | "
                f"{sub['best_accuracy'].mean():.4f} ± {sub['best_accuracy'].std(ddof=0):.4f} | "
                f"{sub['best_balanced_accuracy'].mean():.4f} ± {sub['best_balanced_accuracy'].std(ddof=0):.4f} | "
                f"{sub['best_macro_f1'].mean():.4f} ± {sub['best_macro_f1'].std(ddof=0):.4f} | "
                f"{sub['best_mel_recall'].mean():.4f} ± {sub['best_mel_recall'].std(ddof=0):.4f} | "
                f"{sub['op_mel_recall'].mean():.4f} ± {sub['op_mel_recall'].std(ddof=0):.4f} | "
                f"{sub['best_mel_auc'].mean():.4f} ± {sub['best_mel_auc'].std(ddof=0):.4f} | "
                f"{sub['best_macro_auc_ovr'].mean():.4f} ± {sub['best_macro_auc_ovr'].std(ddof=0):.4f} | "
                f"**{gate_str}** |"
            )

        lines.extend([
            "",
            "## 3. Detalle por Semilla (`seed42`, `seed43`, `seed44`)",
            "",
            "| Arquitectura | Seed | Últ. Acc | Últ. Bal Acc | Últ. Macro-F1 | Últ. MEL | Mejor Acc | Mejor Bal Acc | Mejor Macro-F1 | Mejor MEL | s/época | Gate |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ])
        for _, r in df.iterrows():
            g = "PASS" if r["gate_passed"] else "FAIL"
            lines.append(
                f"| `{r['arch']}` | {int(r['seed'])} | "
                f"{r['last_accuracy']:.4f} | {r['last_balanced_accuracy']:.4f} | "
                f"{r['last_macro_f1']:.4f} | {r['last_mel_recall']:.4f} | "
                f"{r['best_accuracy']:.4f} | {r['best_balanced_accuracy']:.4f} | "
                f"{r['best_macro_f1']:.4f} | {r['best_mel_recall']:.4f} | "
                f"{r['sec_per_epoch']:.1f} | {g} |"
            )

    lines.extend([
        "",
        "## Historial de cambios",
        f"- **{datetime.now().strftime('%Y-%m-%d')}:** Generado reporte de validación de la suite `{suite_spec.get('suite', 'main_v1')}` (Fase D).",
    ])
    report_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return df


def select_winner_architecture(summary_df: pd.DataFrame) -> dict:
    """
    Selecciona el ganador según §7.2:
    Mayor media de Macro-F1 de la última época. Si dos están dentro de una
    desviación estándar, elige el más simple y rápido (menor número de parámetros / s_per_epoch).
    """
    grouped = []
    for arch, sub in summary_df.groupby("arch"):
        grouped.append({
            "arch": arch,
            "mean_last_macro_f1": float(sub["last_macro_f1"].mean()),
            "std_last_macro_f1": float(sub["last_macro_f1"].std(ddof=0)),
            "mean_best_macro_f1": float(sub["best_macro_f1"].mean()),
            "total_params": int(sub["total_params"].iloc[0]),
            "mean_sec_per_epoch": float(sub["sec_per_epoch"].mean()),
        })
    grouped.sort(key=lambda x: x["mean_last_macro_f1"], reverse=True)
    top = grouped[0]
    margin = max(top["std_last_macro_f1"], 1e-6)
    within_one_std = [
        g for g in grouped
        if (top["mean_last_macro_f1"] - g["mean_last_macro_f1"]) <= margin
    ]
    if len(within_one_std) > 1:
        within_one_std.sort(key=lambda g: (g["total_params"], g["mean_sec_per_epoch"]))
        winner = within_one_std[0]
        reason = "tie_within_1_std_simpler_and_faster"
    else:
        winner = top
        reason = "highest_mean_last_macro_f1"
    return {
        "winner_arch": winner["arch"],
        "selection_reason": reason,
        "winner_stats": winner,
        "ranking": grouped,
    }


def inspect_phase_e_guards(
    suite_spec: dict,
    suite_dir: Path,
    repo_root: Path = REPO_ROOT,
    required_tag: str = "suite-main-v1-frozen",
) -> dict:
    """Estado de las 3 guardas de Fase E, sin lanzar excepciones ni escribir nada."""
    head_commit = _get_git_head(repo_root)
    tag_commit = _get_tag_commit(required_tag, repo_root)
    plan = build_execution_plan(suite_spec)
    missing_done = []
    for item in plan:
        run_subdir = item.get("run_subdir", item["arch"])
        done_path = suite_dir / run_subdir / f"seed{item['seed']}" / "DONE.json"
        if not done_path.exists():
            missing_done.append(f"{run_subdir}/seed{item['seed']}")
    test_done_path = suite_dir / "phase_e" / "TEST_DONE.json"
    return {
        "git_head": head_commit,
        "tag_name": required_tag,
        "tag_commit": tag_commit,
        "tag_exists": tag_commit is not None,
        "tag_points_to_head": tag_commit is not None and tag_commit == head_commit,
        "n_expected_done": len(plan),
        "n_done": len(plan) - len(missing_done),
        "missing_done": missing_done,
        "test_done_path": test_done_path,
        "test_done_exists": test_done_path.exists(),
    }


def verify_phase_e_guards(
    suite_spec: dict,
    suite_dir: Path,
    repo_root: Path = REPO_ROOT,
    required_tag: str = "suite-main-v1-frozen",
    force_retest: bool = False,
    retest_reason: str | None = None,
) -> dict:
    """
    Verifica las 3 guardas obligatorias de Fase E (§7.1):
    1. El tag git `suite-main-v1-frozen` existe y apunta a `HEAD`.
    2. Existen los 15 `DONE.json`.
    3. No existe `phase_e/TEST_DONE.json` (salvo `--force-retest --retest-reason`).
    """
    st = inspect_phase_e_guards(suite_spec, suite_dir, repo_root=repo_root, required_tag=required_tag)
    head_commit, tag_commit = st["git_head"], st["tag_commit"]
    if tag_commit is None:
        raise RuntimeError(
            f"Fase E bloqueada: no existe el tag git '{required_tag}'."
        )
    if tag_commit != head_commit:
        raise RuntimeError(
            f"Fase E bloqueada: el tag '{required_tag}' ({tag_commit[:8]}) "
            f"no apunta al HEAD actual ({head_commit[:8]})."
        )

    missing_done = st["missing_done"]
    if missing_done:
        raise RuntimeError(
            f"Fase E bloqueada: faltan {len(missing_done)} archivos DONE.json: {missing_done}"
        )

    test_done_path = st["test_done_path"]
    if st["test_done_exists"]:
        if not force_retest or not (retest_reason and retest_reason.strip()):
            raise RuntimeError(
                f"Fase E bloqueada: ya existe {test_done_path}. "
                f"Para re-evaluar se requiere --force-retest y --retest-reason '<motivo>'."
            )

    return {
        "git_head": head_commit,
        "tag_name": required_tag,
        "tag_commit": tag_commit,
        "force_retest": bool(force_retest),
        "retest_reason": retest_reason,
    }


ENS9_ARCHS = ("densenet121", "mobilenetv3", "densenet121_bilstm")
PRETRAINED_4_ARCHS = ("densenet121", "resnet50", "mobilenetv3", "densenet121_bilstm")
ALL_5_ARCHS = ("densenet121", "resnet50", "mobilenetv3", "densenet121_bilstm", "cnn_bilstm")


def compute_mel_threshold_midpoint_rule(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    mel_idx: int = 4,
    sweep: np.ndarray | None = None,
    gate_thresholds: dict | None = None,
) -> dict:
    """
    Regla preregistrada de umbral MEL (Adenda v3.1, Parte 2 §4):
    - Sobre val, barrido de t de 0.05 a 0.60 en pasos de 0.01.
    - Se toma el intervalo contiguo de t que cumple los 4 criterios del gate y
      `t = punto medio del intervalo`, redondeado a 0.01 (ROUND_HALF_UP).
    - Si no hay intervalo, usa `argmax` y marca `"gate no alcanzado"` con la frontera.
    """
    from decimal import Decimal, ROUND_HALF_UP
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )
    from src.evaluation.metrics import apply_mel_threshold, _specificity_by_class

    if sweep is None:
        sweep = np.round(np.arange(0.05, 0.6001, 0.01), 2)
    else:
        sweep = np.round(np.asarray(sweep, dtype=np.float64), 2)

    if gate_thresholds is None:
        gate_thresholds = {
            "accuracy": 0.80,
            "balanced_accuracy": 0.65,
            "macro_f1": 0.65,
            "mel_recall": 0.65,
        }

    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(y_proba, dtype=np.float64)
    n_classes = probs.shape[1]
    class_indices = list(range(n_classes))

    def _eval_preds(preds: np.ndarray, threshold_val: float | None) -> dict:
        acc = float(accuracy_score(y_true, preds))
        bal_acc = float(balanced_accuracy_score(y_true, preds))
        macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        mel_rec = float(recall_score(y_true == mel_idx, preds == mel_idx, zero_division=0))
        mel_prec = float(precision_score(y_true == mel_idx, preds == mel_idx, zero_division=0))
        cm = confusion_matrix(y_true, preds, labels=class_indices)
        spec = float(_specificity_by_class(cm)[mel_idx])
        passes = (
            acc >= gate_thresholds["accuracy"]
            and bal_acc >= gate_thresholds["balanced_accuracy"]
            and macro_f1 >= gate_thresholds["macro_f1"]
            and mel_rec >= gate_thresholds["mel_recall"]
        )
        return {
            "threshold": threshold_val,
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "mel_recall": mel_rec,
            "mel_precision": mel_prec,
            "mel_specificity": spec,
            "passes_gate": bool(passes),
        }

    table = []
    for t in sweep:
        t_float = float(np.round(t, 2))
        preds = apply_mel_threshold(probs, t_float, mel_idx=mel_idx)
        table.append(_eval_preds(preds, t_float))

    argmax_preds = np.argmax(probs, axis=1)
    argmax_metrics = _eval_preds(argmax_preds, None)

    frontier_acc80 = [r for r in table if r["accuracy"] >= 0.80]
    best_frontier_80 = (
        max(frontier_acc80, key=lambda r: (r["mel_recall"], r["macro_f1"]))
        if frontier_acc80 else None
    )
    frontier_acc78 = [r for r in table if r["accuracy"] >= 0.78]
    best_frontier_78 = (
        max(frontier_acc78, key=lambda r: (r["mel_recall"], r["macro_f1"]))
        if frontier_acc78 else None
    )
    frontier = {
        "acc_ge_080": best_frontier_80,
        "acc_ge_078": best_frontier_78,
    }

    # Identificar intervalos contiguos donde passes_gate == True
    segments: list[list[dict]] = []
    current_seg: list[dict] = []
    for row in table:
        if row["passes_gate"]:
            current_seg.append(row)
        else:
            if current_seg:
                segments.append(current_seg)
                current_seg = []
    if current_seg:
        segments.append(current_seg)

    if segments:
        # Si hay varios segmentos, elegir el más largo (desempate: mayor Macro-F1 medio)
        best_seg = max(
            segments,
            key=lambda seg: (len(seg), float(np.mean([r["macro_f1"] for r in seg]))),
        )
        t_low = float(best_seg[0]["threshold"])
        t_high = float(best_seg[-1]["threshold"])
        mid_dec = (Decimal(str(t_low)) + Decimal(str(t_high))) / Decimal("2")
        t_mid = float(mid_dec.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

        # Buscar fila exacta en la tabla o evaluar en t_mid
        matching = [r for r in table if abs(r["threshold"] - t_mid) < 1e-6]
        selected_metrics = matching[0] if matching else _eval_preds(
            apply_mel_threshold(probs, t_mid, mel_idx=mel_idx), t_mid
        )
        return {
            "gate_passed": True,
            "status": "gate_alcanzado",
            "decision_mode": "mel_threshold",
            "interval": [t_low, t_high],
            "interval_points": len(best_seg),
            "selected_threshold": t_mid,
            "selected": selected_metrics,
            "argmax": argmax_metrics,
            "frontier": frontier,
            "sweep_table": table,
        }

    return {
        "gate_passed": False,
        "status": "gate no alcanzado",
        "decision_mode": "argmax",
        "interval": None,
        "interval_points": 0,
        "selected_threshold": None,
        "selected": argmax_metrics,
        "argmax": argmax_metrics,
        "frontier": frontier,
        "sweep_table": table,
    }


def _resolve_candidate_run_dir(
    suite_dir: Path,
    arch: str,
    seed: int,
    adopted_recipe: str = "pretrained_v1",
) -> Path:
    """
    Resuelve el directorio de una corrida (`arch`, `seed`) considerando si `adopted_recipe`
    proviene de `suite_reg_v1` o del propio `suite_dir`.
    """
    default_recipe = "scratch_v1" if arch == "cnn_bilstm" else "pretrained_v1"
    if adopted_recipe != default_recipe:
        reg_dir_recipe = suite_dir.parent / "suite_reg_v1" / adopted_recipe / f"seed{seed}"
        if (reg_dir_recipe / "DONE.json").exists():
            return reg_dir_recipe
        reg_dir_arch = suite_dir.parent / "suite_reg_v1" / f"{arch}_{adopted_recipe}" / f"seed{seed}"
        if (reg_dir_arch / "DONE.json").exists():
            return reg_dir_arch
    return suite_dir / arch / f"seed{seed}"


def _load_last_epoch_val_probs_and_ckpt(run_dir: Path) -> tuple[np.ndarray, str, dict]:
    done = json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))
    val_last_path = run_dir / "val_last_probs.npy"
    val_best_path = run_dir / "val_probs.npy"
    probs = np.load(val_last_path if val_last_path.exists() else val_best_path)
    last_ckpt = run_dir / "last_model.keras"
    best_ckpt = run_dir / "best_model.keras"
    ckpt_path = str((last_ckpt if last_ckpt.exists() else best_ckpt).resolve())
    return probs, ckpt_path, done


def _collect_phase_e_runs(suite_spec: dict, suite_dir: Path) -> list[dict]:
    """
    Resuelve (solo lectura) las corridas candidatas de la Fase E con su receta adoptada, `DONE.json`,
    `val_last_probs.npy` guardado, `val_labels.npy` y la ruta de `last_model.keras`.
    """
    adopted_recipes_cfg = suite_spec.get("adopted_recipes", {})
    runs = []
    for item in build_execution_plan(suite_spec):
        arch = item["arch"]
        seed = int(item["seed"])
        adopted_rec = adopted_recipes_cfg.get(arch, item["recipe"])
        run_dir = _resolve_candidate_run_dir(suite_dir, arch, seed, adopted_recipe=adopted_rec)
        val_probs, ckpt_path, done = _load_last_epoch_val_probs_and_ckpt(run_dir)
        runs.append({
            "arch": arch,
            "seed": seed,
            "recipe": adopted_rec,
            "run_dir": run_dir,
            "done": done,
            "checkpoint_path": ckpt_path,
            "val_probs_saved": val_probs,
            "val_labels": np.load(run_dir / "val_labels.npy"),
        })
    for r in runs[1:]:
        if not np.array_equal(r["val_labels"], runs[0]["val_labels"]):
            raise RuntimeError(
                f"val_labels.npy de {r['arch']}/seed{r['seed']} no coincide con el de "
                f"{runs[0]['arch']}/seed{runs[0]['seed']}."
            )
    return runs


def build_phase_e_candidates(
    runs: list[dict],
    probs_by_key: dict[str, np.ndarray],
    seeds: list[int],
) -> dict:
    """
    Construye, sin escribir nada, el candidato principal `ENS-9`, los secundarios y los ensembles por
    semilla aplicando la regla del punto medio sobre `probs_by_key` (`"{arch}/seed{seed}"` -> probs de val):
    - 15 corridas individuales (`argmax`),
    - 5 ensembles de 3 semillas por arquitectura,
    - ensemble de 4 preentrenadas (12 modelos),
    - ensemble de las 5 arquitecturas (15 modelos).
    """
    val_labels_ref = runs[0]["val_labels"]
    per_run_info = {}
    val_probs_by_arch_seed: dict[str, dict[int, np.ndarray]] = {}
    ckpts_by_arch_seed: dict[str, dict[int, str]] = {}
    recipes_by_arch: dict[str, str] = {}

    for r in runs:
        arch, seed = r["arch"], r["seed"]
        key = f"{arch}/seed{seed}"
        val_probs = probs_by_key[key]
        recipes_by_arch[arch] = r["recipe"]
        rule_res = compute_mel_threshold_midpoint_rule(val_labels_ref, val_probs, mel_idx=4)
        per_run_info[key] = {
            "arch": arch,
            "seed": seed,
            "recipe": r["done"].get("recipe", r["recipe"]),
            "checkpoint_path": r["checkpoint_path"],
            "checkpoint_type": "last_model.keras",
            "tta": False,
            "decision_mode_secondary": "argmax",
            "gate_passed": rule_res["gate_passed"],
            "status": rule_res["status"],
            "interval": rule_res["interval"],
            "selected_threshold": rule_res["selected_threshold"],
            "selected_val_metrics": rule_res["selected"],
            "argmax_val_metrics": rule_res["argmax"],
            "frontier": rule_res["frontier"],
            "tta_improved": False,
            "tta_val_macro_f1": None,
            "sweep_table": rule_res["sweep_table"],
        }
        val_probs_by_arch_seed.setdefault(arch, {})[seed] = val_probs
        ckpts_by_arch_seed.setdefault(arch, {})[seed] = r["checkpoint_path"]

    def _build_ensemble_candidate(name: str, archs: tuple[str, ...]) -> dict:
        avail_archs = [a for a in archs if a in val_probs_by_arch_seed]
        probs_list = []
        ckpt_list = []
        composition = []
        for a in avail_archs:
            for s in seeds:
                if s in val_probs_by_arch_seed[a]:
                    probs_list.append(val_probs_by_arch_seed[a][s])
                    ckpt_list.append(ckpts_by_arch_seed[a][s])
                    composition.append({
                        "arch": a,
                        "seed": s,
                        "recipe": recipes_by_arch.get(a, "pretrained_v1"),
                        "checkpoint": ckpts_by_arch_seed[a][s],
                    })
        avg_probs = np.mean(probs_list, axis=0)
        avg_probs = avg_probs / np.maximum(np.sum(avg_probs, axis=1, keepdims=True), 1e-12)
        rule_res = compute_mel_threshold_midpoint_rule(val_labels_ref, avg_probs, mel_idx=4)
        return {
            "name": name,
            "architectures": list(avail_archs),
            "seeds": seeds,
            "n_models": len(probs_list),
            "adopted_recipes": {a: recipes_by_arch.get(a, "pretrained_v1") for a in avail_archs},
            "checkpoints": ckpt_list,
            "composition": composition,
            "tta": False,
            "gate_passed": rule_res["gate_passed"],
            "status": rule_res["status"],
            "decision_mode": rule_res["decision_mode"],
            "interval": rule_res["interval"],
            "interval_points": rule_res["interval_points"],
            "selected_threshold": rule_res["selected_threshold"],
            "selected_val_metrics": rule_res["selected"],
            "argmax_val_metrics": rule_res["argmax"],
            "frontier": rule_res["frontier"],
        }

    # Candidato principal: ENS-9 ({densenet121, mobilenetv3, densenet121_bilstm} x {42, 43, 44})
    primary_ens9 = _build_ensemble_candidate("ENS-9", ENS9_ARCHS)

    # Candidatos secundarios: ensembles de 3 semillas por arquitectura, 4 preentrenadas y las 5
    arch_ensembles_3seeds = {
        arch: _build_ensemble_candidate(f"ens_{arch}_3seeds", (arch,))
        for arch in val_probs_by_arch_seed.keys()
    }
    ens_4_pretrained = _build_ensemble_candidate("ens_4_pretrained", PRETRAINED_4_ARCHS)
    ens_all_5 = _build_ensemble_candidate("ens_all_5", ALL_5_ARCHS)

    # También mantenemos ensembles_val por semilla para compatibilidad
    ensembles_by_seed = {}
    for s in seeds:
        s_probs = [val_probs_by_arch_seed[a][s] for a in val_probs_by_arch_seed if s in val_probs_by_arch_seed[a]]
        avg_s = np.mean(s_probs, axis=0)
        r_s = compute_mel_threshold_midpoint_rule(val_labels_ref, avg_s, mel_idx=4)
        ensembles_by_seed[f"seed{s}"] = {
            "seed": s,
            "argmax": r_s["argmax"],
            "selected": r_s["selected"],
            "gate_passed": r_s["gate_passed"],
            "interval": r_s["interval"],
            "selected_threshold": r_s["selected_threshold"],
        }

    return {
        "primary_candidate": primary_ens9,
        "individual_runs": per_run_info,
        "arch_ensembles_3seeds": arch_ensembles_3seeds,
        "ens_4_pretrained": ens_4_pretrained,
        "ens_all_5": ens_all_5,
        "ensembles_val": ensembles_by_seed,
    }


def repredict_val_for_phase_e(
    runs: list[dict],
    out_dir: Path,
    val_predict_fn=None,
) -> dict[str, np.ndarray]:
    """
    Re-predice val para cada corrida con `predict_last_model_on_split` (la misma función que se usa
    sobre test), verifica que las etiquetas coincidan con `val_labels.npy` y guarda las probabilidades
    en `out_dir` (`phase_e/val_repredicted/`). `val_predict_fn(run) -> (y_val, probs)` permite inyectar
    un predictor en pruebas.
    """
    if val_predict_fn is None:
        from train import _build_registry
        registry = _build_registry()

        def val_predict_fn(r: dict):
            return predict_last_model_on_split(
                r["arch"], r["seed"], r["recipe"], r["run_dir"], "val", registry=registry
            )

    out_dir.mkdir(parents=True, exist_ok=True)
    probs_by_key = {}
    for r in runs:
        y_val, probs = val_predict_fn(r)
        if not np.array_equal(np.asarray(y_val), r["val_labels"]):
            raise RuntimeError(
                f"Las etiquetas de val re-predichas de {r['arch']}/seed{r['seed']} no coinciden con val_labels.npy."
            )
        probs = np.asarray(probs)
        np.save(out_dir / f"{r['arch']}_seed{r['seed']}_val_probs.npy", probs)
        probs_by_key[f"{r['arch']}/seed{r['seed']}"] = probs
    np.save(out_dir / "val_labels.npy", runs[0]["val_labels"])
    return probs_by_key


def _attach_saved_val_reference(candidate: dict, saved_candidate: dict) -> None:
    candidate["threshold_source"] = "val_repredicted"
    candidate["saved_val_reference"] = {
        "source": "val_last_probs.npy",
        "status": saved_candidate.get("status"),
        "interval": saved_candidate.get("interval"),
        "selected_threshold": saved_candidate.get("selected_threshold"),
        "selected_val_metrics": saved_candidate.get("selected_val_metrics", saved_candidate.get("selected")),
    }


def run_phase_e_validation_stage(
    suite_spec: dict,
    suite_dir: Path,
    eval_tta_fn=None,
    val_predict_fn=None,
) -> dict:
    """
    Preregistro de la Fase E (Adenda v3.1, Parte 2; Adenda v3.4 §4):
    ANTES de abrir cualquier dato de test, sin TTA y con `last_model.keras`:
    1. Re-predice val con `predict_last_model_on_split` (la misma función que se usará en test) y guarda
       las probabilidades en `phase_e/val_repredicted/`.
    2. Construye `ENS-9` y los candidatos secundarios y aplica la regla del punto medio del intervalo
       contiguo del Gate en `0.05..0.60` (paso `0.01`) sobre val RE-PREDICHO.
    3. Registra además, como referencia, el intervalo y `t` calculados con `val_last_probs.npy` guardado.
    4. Escribe `phase_e/preregistro.json` (y `phase_e/mel_operating_point.json`).
    """
    seeds = [int(s) for s in suite_spec.get("seeds", [42, 43, 44])]
    runs = _collect_phase_e_runs(suite_spec, suite_dir)
    phase_e_dir = suite_dir / "phase_e"
    repredicted_dir = phase_e_dir / "val_repredicted"

    probs_repredicted = repredict_val_for_phase_e(runs, repredicted_dir, val_predict_fn=val_predict_fn)
    probs_saved = {f"{r['arch']}/seed{r['seed']}": r["val_probs_saved"] for r in runs}

    cands = build_phase_e_candidates(runs, probs_repredicted, seeds)
    cands_saved = build_phase_e_candidates(runs, probs_saved, seeds)

    _attach_saved_val_reference(cands["primary_candidate"], cands_saved["primary_candidate"])
    for key in ("ens_4_pretrained", "ens_all_5"):
        _attach_saved_val_reference(cands[key], cands_saved[key])
    for group in ("individual_runs", "arch_ensembles_3seeds", "ensembles_val"):
        for k, cand in cands[group].items():
            _attach_saved_val_reference(cand, cands_saved[group][k])

    rows_for_winner = [
        {
            "arch": r["arch"],
            "seed": r["seed"],
            "last_macro_f1": r["done"]["val_last_epoch"]["macro_f1"],
            "best_macro_f1": r["done"]["val_best_ckpt"]["macro_f1"],
            "total_params": r["done"]["total_params"],
            "sec_per_epoch": r["done"]["sec_per_epoch"],
        }
        for r in runs
    ]
    winner_info = select_winner_architecture(pd.DataFrame(rows_for_winner))
    per_run_info = cands["individual_runs"]

    preregistro_payload = {
        "generated_at": datetime.now().isoformat(),
        "rule": {
            "checkpoint_policy": "last_model.keras (última época de cada corrida)",
            "tta_enabled": False,
            "mel_threshold_grid": {"start": 0.05, "stop": 0.60, "step": 0.01},
            "gate_thresholds": {
                "accuracy": 0.80,
                "balanced_accuracy": 0.65,
                "macro_f1": 0.65,
                "mel_recall": 0.65,
            },
            "selection_rule": (
                "Intervalo contiguo de t en [0.05, 0.60] (paso 0.01) que cumple los 4 criterios del gate; "
                "t = punto medio del intervalo redondeado a 0.01. Si no hay intervalo, usa argmax y marca "
                "'gate no alcanzado' con la frontera."
            ),
            "threshold_source": "val_repredicted",
            "threshold_source_detail": (
                "La regla usa val re-predicho con predict_last_model_on_split (misma función que test, sin TTA), "
                "guardado en phase_e/val_repredicted/. El intervalo y t con val_last_probs.npy guardado se "
                "registran solo como referencia en 'saved_val_reference'."
            ),
            "val_repredicted_dir": str(repredicted_dir.resolve()),
        },
        "primary_candidate": cands["primary_candidate"],
        "secondary_candidates": {
            "individual_runs": {
                k: {kk: vv for kk, vv in v.items() if kk != "sweep_table"}
                for k, v in per_run_info.items()
            },
            "arch_ensembles_3seeds": cands["arch_ensembles_3seeds"],
            "ens_4_pretrained": cands["ens_4_pretrained"],
            "ens_all_5": cands["ens_all_5"],
        },
        "winner": winner_info,
        "runs": per_run_info,
        "ensembles_val": cands["ensembles_val"],
    }

    phase_e_dir.mkdir(parents=True, exist_ok=True)
    (phase_e_dir / "preregistro.json").write_text(
        json.dumps(preregistro_payload, indent=2), encoding="utf-8"
    )
    (phase_e_dir / "mel_operating_point.json").write_text(
        json.dumps(preregistro_payload, indent=2), encoding="utf-8"
    )
    return preregistro_payload


def _bootstrap_primary_candidate_test_ci(
    y_true: np.ndarray,
    probs: np.ndarray,
    y_pred: np.ndarray,
    mel_idx: int = 4,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict:
    """
    Calcula IC 95% por bootstrap (1000 remuestreos) para el candidato principal ENS-9 en test:
    accuracy, balanced_accuracy, macro_f1, mel_sensitivity, mel_specificity y mel_auc.
    """
    from sklearn.metrics import (
        accuracy_score,
        balanced_accuracy_score,
        confusion_matrix,
        f1_score,
        recall_score,
        roc_auc_score,
    )
    from src.evaluation.metrics import _specificity_by_class

    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=int)
    n_classes = probs.shape[1]
    labels_idx = list(range(n_classes))

    rng = np.random.default_rng(seed)
    n = len(y_true)
    samples = {
        "accuracy": np.empty(n_boot, dtype=np.float64),
        "balanced_accuracy": np.empty(n_boot, dtype=np.float64),
        "macro_f1": np.empty(n_boot, dtype=np.float64),
        "mel_sensitivity": np.empty(n_boot, dtype=np.float64),
        "mel_specificity": np.empty(n_boot, dtype=np.float64),
        "mel_auc": np.empty(n_boot, dtype=np.float64),
    }

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        pr = probs[idx]
        samples["accuracy"][b] = accuracy_score(yt, yp)
        samples["balanced_accuracy"][b] = balanced_accuracy_score(yt, yp)
        samples["macro_f1"][b] = f1_score(yt, yp, average="macro", zero_division=0)
        samples["mel_sensitivity"][b] = recall_score(yt == mel_idx, yp == mel_idx, zero_division=0)
        cm_b = confusion_matrix(yt, yp, labels=labels_idx)
        samples["mel_specificity"][b] = _specificity_by_class(cm_b)[mel_idx]
        mel_bin = (yt == mel_idx).astype(int)
        if 0 < mel_bin.sum() < len(mel_bin):
            samples["mel_auc"][b] = roc_auc_score(mel_bin, pr[:, mel_idx])
        else:
            samples["mel_auc"][b] = np.nan

    ci95 = {}
    for k, arr in samples.items():
        valid = arr[~np.isnan(arr)]
        if len(valid) > 0:
            ci95[k] = [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]
        else:
            ci95[k] = [float("nan"), float("nan")]
    return ci95


def evaluate_candidates_on_test_arrays(
    y_test: np.ndarray,
    test_probs_by_arch_seed: dict[str, dict[int, np.ndarray]],
    preregistro: dict,
    suite_dir: Path,
    bootstrap_samples: int = 1000,
) -> dict:
    """
    Evalúa en test (una sola vez) el candidato principal ENS-9 y todos los secundarios
    usando los umbrales y reglas fijados en `preregistro`.
    """
    from src.data.dataset_loader import CLASS_ORDER
    from src.evaluation.metrics import apply_mel_threshold, compute_metrics_from_arrays

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    mel_idx = label_map["mel"]
    phase_e_dir = suite_dir / "phase_e"
    phase_e_dir.mkdir(parents=True, exist_ok=True)

    # 1. Candidato principal: ENS-9
    ens9_reg = preregistro["primary_candidate"]
    ens9_probs_list = [
        test_probs_by_arch_seed[c["arch"]][int(c["seed"])]
        for c in ens9_reg["composition"]
        if c["arch"] in test_probs_by_arch_seed and int(c["seed"]) in test_probs_by_arch_seed[c["arch"]]
    ]
    ens9_probs = np.mean(ens9_probs_list, axis=0)
    ens9_probs = ens9_probs / np.maximum(np.sum(ens9_probs, axis=1, keepdims=True), 1e-12)
    np.save(phase_e_dir / "ens9_test_probs.npy", ens9_probs)

    t_ens9 = ens9_reg["selected_threshold"]
    if t_ens9 is not None and ens9_reg["decision_mode"] == "mel_threshold":
        ens9_preds = apply_mel_threshold(ens9_probs, float(t_ens9), mel_idx=mel_idx)
    else:
        ens9_preds = np.argmax(ens9_probs, axis=1)

    ens9_summary, ens9_report, ens9_cm, ens9_norm_cm = compute_metrics_from_arrays(
        y_test, ens9_probs, label_map, mel_class_index=mel_idx,
        y_pred=ens9_preds, bootstrap_samples=bootstrap_samples, seed=42,
    )
    ens9_argmax_summary, _, _, _ = compute_metrics_from_arrays(
        y_test, ens9_probs, label_map, mel_class_index=mel_idx,
        bootstrap_samples=bootstrap_samples, seed=42,
    )
    ens9_ci95 = _bootstrap_primary_candidate_test_ci(
        y_test, ens9_probs, ens9_preds, mel_idx=mel_idx, n_boot=bootstrap_samples, seed=42
    )
    ens9_summary["bootstrap_ci95_full"] = ens9_ci95

    (phase_e_dir / "ens9_test_summary.json").write_text(json.dumps(ens9_summary, indent=2), encoding="utf-8")
    (phase_e_dir / "ens9_test_classification_report.txt").write_text(ens9_report, encoding="utf-8")
    np.savetxt(phase_e_dir / "ens9_test_confusion_matrix.csv", ens9_cm, fmt="%d", delimiter=",")
    np.savetxt(phase_e_dir / "ens9_test_confusion_matrix_normalized.csv", ens9_norm_cm, delimiter=",")

    val_m = ens9_reg["selected_val_metrics"]
    val_vs_test_ens9 = {
        "threshold_applied": t_ens9,
        "decision_mode": ens9_reg["decision_mode"],
        "val": {
            "accuracy": val_m["accuracy"],
            "balanced_accuracy": val_m["balanced_accuracy"],
            "macro_f1": val_m["macro_f1"],
            "mel_sensitivity": val_m["mel_recall"],
            "mel_specificity": val_m["mel_specificity"],
        },
        "test": {
            "accuracy": ens9_summary["accuracy"],
            "balanced_accuracy": ens9_summary["balanced_accuracy"],
            "macro_f1": ens9_summary["macro_f1"],
            "mel_sensitivity": ens9_summary["recall_melanoma"],
            "mel_specificity": ens9_summary["mel_specificity"],
            "mel_auc": ens9_summary["mel_auc"],
            "macro_auc_ovr": ens9_summary["macro_auc_ovr"],
            "ci95": ens9_ci95,
        },
    }

    # 2. Candidatos secundarios: 15 corridas individuales (argmax)
    individual_test = {}
    for arch, seed_dict in test_probs_by_arch_seed.items():
        for seed, probs in seed_dict.items():
            key = f"{arch}/seed{seed}"
            s_argmax, _, _, _ = compute_metrics_from_arrays(
                y_test, probs, label_map, mel_class_index=mel_idx, bootstrap_samples=0, seed=seed
            )
            individual_test[key] = {
                "arch": arch,
                "seed": seed,
                "decision_mode": "argmax",
                "tta_used": False,
                "argmax": s_argmax,
            }

    # 3. Candidatos secundarios: ensembles de 3 semillas por arquitectura, 4 preentrenadas y las 5
    def _eval_sec_ens(cand_reg: dict) -> dict:
        p_list = [
            test_probs_by_arch_seed[c["arch"]][int(c["seed"])]
            for c in cand_reg["composition"]
            if c["arch"] in test_probs_by_arch_seed and int(c["seed"]) in test_probs_by_arch_seed[c["arch"]]
        ]
        p_avg = np.mean(p_list, axis=0)
        p_avg = p_avg / np.maximum(np.sum(p_avg, axis=1, keepdims=True), 1e-12)
        s_argmax, _, _, _ = compute_metrics_from_arrays(
            y_test, p_avg, label_map, mel_class_index=mel_idx, bootstrap_samples=0, seed=42
        )
        t_sel = cand_reg["selected_threshold"]
        if t_sel is not None and cand_reg["decision_mode"] == "mel_threshold":
            preds_op = apply_mel_threshold(p_avg, float(t_sel), mel_idx=mel_idx)
            s_op, _, _, _ = compute_metrics_from_arrays(
                y_test, p_avg, label_map, mel_class_index=mel_idx,
                y_pred=preds_op, bootstrap_samples=0, seed=42,
            )
        else:
            s_op = s_argmax
        return {
            "name": cand_reg["name"],
            "threshold_applied": t_sel,
            "decision_mode": cand_reg["decision_mode"],
            "argmax": s_argmax,
            "operating_point": s_op,
        }

    sec_reg = preregistro["secondary_candidates"]
    arch_ens_test = {
        arch: _eval_sec_ens(c_reg)
        for arch, c_reg in sec_reg["arch_ensembles_3seeds"].items()
    }
    ens4_test = _eval_sec_ens(sec_reg["ens_4_pretrained"])
    ens5_test = _eval_sec_ens(sec_reg["ens_all_5"])

    return {
        "primary_candidate": {
            "name": "ENS-9",
            "threshold_applied": t_ens9,
            "decision_mode": ens9_reg["decision_mode"],
            "operating_point": ens9_summary,
            "argmax": ens9_argmax_summary,
            "val_vs_test": val_vs_test_ens9,
        },
        "secondary_candidates": {
            "individual_runs": individual_test,
            "arch_ensembles_3seeds": arch_ens_test,
            "ens_4_pretrained": ens4_test,
            "ens_all_5": ens5_test,
        },
        "runs": individual_test,
    }


def run_phase_e(
    suite_spec: dict,
    suite_dir: Path,
    repo_root: Path = REPO_ROOT,
    force_retest: bool = False,
    retest_reason: str | None = None,
    test_evaluator_fn=None,
    val_predict_fn=None,
) -> dict:
    """
    Ejecuta la Fase E completa respetando el orden estricto (Adenda v3.1, Parte 2; Adenda v3.4):
    1. Verificar guardas (`verify_phase_e_guards`).
    2. Re-predecir val (`phase_e/val_repredicted/`), ejecutar la etapa de preregistro
       (`run_phase_e_validation_stage`) y escribir `phase_e/preregistro.json` ANTES de abrir test.
    3. Evaluar `test` una sola vez (principal ENS-9 + secundarios, con `last_model.keras`, sin TTA)
       y escribir `phase_e/TEST_DONE.json`.
    """
    guards = verify_phase_e_guards(
        suite_spec,
        suite_dir,
        repo_root=repo_root,
        force_retest=force_retest,
        retest_reason=retest_reason,
    )

    # Paso 2: Solo validación -> escribe phase_e/preregistro.json ANTES de abrir cualquier dato de test
    preregistro = run_phase_e_validation_stage(suite_spec, suite_dir, val_predict_fn=val_predict_fn)
    prereg_path = suite_dir / "phase_e" / "preregistro.json"
    if not prereg_path.exists():
        raise RuntimeError("Error interno: no se escribió phase_e/preregistro.json antes de test.")

    # Paso 3: Evaluar test una sola vez
    if test_evaluator_fn is not None:
        test_results = test_evaluator_fn(suite_spec, suite_dir, preregistro)
    else:
        test_results = _evaluate_suite_on_real_test(suite_spec, suite_dir, preregistro)

    test_done_payload = {
        "completed_at": datetime.now().isoformat(),
        "guards": guards,
        "preregistro_path": str(prereg_path.resolve()),
        "primary_candidate": preregistro["primary_candidate"]["name"],
        "winner": preregistro["winner"],
        "test_results": test_results,
    }
    phase_e_dir = suite_dir / "phase_e"
    (phase_e_dir / "TEST_DONE.json").write_text(
        json.dumps(test_done_payload, indent=2), encoding="utf-8"
    )
    return test_done_payload


def _eval_recipe_config(arch: str, seed: int, recipe_name: str) -> dict:
    config = load_recipe_config(recipe_name)
    config["architecture"] = arch
    config["seed"] = seed
    config["data_dir"] = str((TRAINING_DIR / config["data_dir"]).resolve())
    config["metadata_csv"] = str((TRAINING_DIR / config["metadata_csv"]).resolve())
    config["split"]["csv"] = str((TRAINING_DIR / config["split"]["csv"]).resolve())
    return config


def predict_last_model_on_split(
    arch: str,
    seed: int,
    recipe_name: str,
    run_dir: Path,
    split: str,
    registry=None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Predice `split` ('val' o 'test') con el checkpoint final de una corrida, sin TTA, usando
    `DatasetLoader` y el `preprocess_fn` de la arquitectura. Es la misma ruta de código que usa
    la Fase E sobre test, de modo que verificarla en val la valida.
    """
    import tensorflow as tf
    from train import _build_registry
    from src.data.dataset_loader import DatasetLoader
    from src.training.trainer import SparseClassRecall
    from src.evaluation.metrics import _collect_predictions

    if split not in ("val", "test"):
        raise ValueError(f"split no soportado: {split}")
    registry = registry or _build_registry()
    config = _eval_recipe_config(arch, seed, recipe_name)

    builder = registry.get(arch)
    loader = DatasetLoader(config, builder.get_preprocess_fn())
    _, val_ds, test_ds = loader.build()

    last_ckpt = run_dir / "last_model.keras"
    ckpt_path = last_ckpt if last_ckpt.exists() else (run_dir / "best_model.keras")
    tf.keras.backend.clear_session()
    model = tf.keras.models.load_model(
        ckpt_path, custom_objects={"SparseClassRecall": SparseClassRecall}
    )

    # Sin TTA en Fase E (Adenda v3.1, Parte 2 §3)
    return _collect_predictions(model, val_ds if split == "val" else test_ds, tta=False)


def _evaluate_suite_on_real_test(suite_spec: dict, suite_dir: Path, preregistro: dict) -> dict:
    from train import _build_registry
    from src.data.dataset_loader import CLASS_ORDER
    from src.evaluation.metrics import compute_metrics_from_arrays

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    mel_idx = label_map["mel"]
    registry = _build_registry()
    plan = build_execution_plan(suite_spec)
    adopted_recipes_cfg = suite_spec.get("adopted_recipes", {})

    test_probs_by_arch_seed: dict[str, dict[int, np.ndarray]] = {}
    test_labels_ref = None

    for item in plan:
        arch = item["arch"]
        seed = int(item["seed"])
        recipe_name = adopted_recipes_cfg.get(arch, item["recipe"])
        run_dir = _resolve_candidate_run_dir(suite_dir, arch, seed, adopted_recipe=recipe_name)

        y_test, test_probs = predict_last_model_on_split(
            arch, seed, recipe_name, run_dir, "test", registry=registry
        )
        test_labels_ref = y_test
        np.save(run_dir / "test_last_probs.npy", test_probs)
        np.save(run_dir / "test_probs.npy", test_probs)
        np.save(run_dir / "test_labels.npy", y_test)
        test_probs_by_arch_seed.setdefault(arch, {})[seed] = test_probs

        argmax_summary, report_txt, cm, norm_cm = compute_metrics_from_arrays(
            y_test, test_probs, label_map, mel_class_index=mel_idx, bootstrap_samples=200, seed=seed
        )
        (run_dir / "test_summary_argmax.json").write_text(json.dumps(argmax_summary, indent=2), encoding="utf-8")
        (run_dir / "test_classification_report.txt").write_text(report_txt, encoding="utf-8")
        np.savetxt(run_dir / "test_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        np.savetxt(run_dir / "test_confusion_matrix_normalized.csv", norm_cm, delimiter=",")

    return evaluate_candidates_on_test_arrays(
        y_test=test_labels_ref,
        test_probs_by_arch_seed=test_probs_by_arch_seed,
        preregistro=preregistro,
        suite_dir=suite_dir,
        bootstrap_samples=1000,
    )


def print_phase_e_dry_run(
    suite_spec: dict,
    suite_dir: Path,
    repo_root: Path = REPO_ROOT,
    required_tag: str = "suite-main-v1-frozen",
) -> dict:
    """
    Dry-run de la Fase E (Adenda v3.4 §5): imprime guardas, composición de ENS-9, candidatos
    secundarios, política y el intervalo/t PROVISIONAL del principal con `val_last_probs.npy`.
    No escribe ningún archivo, no carga modelos y no abre datos de test.
    """
    seeds = [int(s) for s in suite_spec.get("seeds", [42, 43, 44])]
    st = inspect_phase_e_guards(suite_spec, suite_dir, repo_root=repo_root, required_tag=required_tag)
    phase_e_rel = f"experiments/suite_{suite_spec.get('suite', 'main_v1')}/phase_e"

    def _yn(flag: bool) -> str:
        return "sí" if flag else "no"

    print("=" * 78)
    print(f"DRY RUN — Fase E — Suite: {suite_spec.get('suite', 'main_v1')}  (no escribe nada, no abre test)")
    print("=" * 78)
    print(f"Git HEAD : {st['git_head']}")
    print("-" * 78)
    print("[1] Guardas")
    if st["tag_exists"]:
        print(f"  Tag '{required_tag}'   : existe -> {st['tag_commit'][:12]} | apunta a HEAD: {_yn(st['tag_points_to_head'])}")
    else:
        print(f"  Tag '{required_tag}'   : NO existe")
    print(f"  DONE.json                     : {st['n_done']}/{st['n_expected_done']}"
          + (f"  (faltan: {', '.join(st['missing_done'])})" if st["missing_done"] else ""))
    print(f"  phase_e/TEST_DONE.json        : {'EXISTE' if st['test_done_exists'] else 'no existe'}")
    blockers = []
    if not st["tag_points_to_head"]:
        blockers.append("tag ausente o no apunta a HEAD")
    if st["missing_done"]:
        blockers.append("faltan DONE.json")
    if st["test_done_exists"]:
        blockers.append("TEST_DONE.json ya existe")
    print(f"  Fase E real                   : {'BLOQUEADA (' + '; '.join(blockers) + ')' if blockers else 'habilitada'}")

    print("-" * 78)
    print("[2] Política preregistrada")
    print("  Checkpoint    : last_model.keras (última época de cada corrida)")
    print("  TTA           : desactivado")
    print("  Rejilla de t  : 0.05 .. 0.60, paso 0.01; t = punto medio del intervalo contiguo que cumple el gate")
    print("  Gate          : accuracy >= 0.80, balanced_acc >= 0.65, macro_f1 >= 0.65, mel_recall >= 0.65")
    print("  Fuente de t   : val re-predicho con predict_last_model_on_split -> phase_e/val_repredicted/")

    if st["missing_done"]:
        print("-" * 78)
        print("[3-5] Omitidos: faltan DONE.json, no se pueden resolver candidatos.")
        print("=" * 78)
        return {"guards": st, "primary_provisional": None}

    runs = _collect_phase_e_runs(suite_spec, suite_dir)
    n_last_probs = sum((r["run_dir"] / "val_last_probs.npy").exists() for r in runs)

    print("-" * 78)
    print("[3] Candidato principal ENS-9 = {densenet121, mobilenetv3, densenet121_bilstm} x {42, 43, 44}")
    ens9_runs = [r for a in ENS9_ARCHS for r in runs if r["arch"] == a]
    for i, r in enumerate(ens9_runs, 1):
        ckpt = r["run_dir"] / "last_model.keras"
        try:
            shown = ckpt.resolve().relative_to(TRAINING_DIR)
        except ValueError:
            shown = ckpt
        print(f"  {i}. {r['arch']:<19} seed{r['seed']}  {r['recipe']:<14} {shown}  existe: {_yn(ckpt.exists())}")
    print(f"  last_model.keras presentes: {sum((r['run_dir'] / 'last_model.keras').exists() for r in ens9_runs)}/{len(ens9_runs)}")

    print("-" * 78)
    print("[4] Candidatos secundarios (decisión argmax en individuales; t por punto medio en ensembles)")
    print(f"  - 15 corridas individuales: {', '.join(sorted({r['arch'] for r in runs}, key=ALL_5_ARCHS.index))} x {seeds}")
    for a in ALL_5_ARCHS:
        print(f"  - ens_{a}_3seeds  (3 modelos)")
    print(f"  - ens_4_pretrained  ({len([r for r in runs if r['arch'] in PRETRAINED_4_ARCHS])} modelos: {', '.join(PRETRAINED_4_ARCHS)})")
    print(f"  - ens_all_5  ({len(runs)} modelos)")

    print("-" * 78)
    print("[5] Umbral MEL del principal — PROVISIONAL (val_last_probs.npy guardado)")
    print(f"  val_last_probs.npy presentes: {n_last_probs}/{len(runs)}")
    ens9_probs = np.mean([r["val_probs_saved"] for r in ens9_runs], axis=0)
    ens9_probs = ens9_probs / np.maximum(np.sum(ens9_probs, axis=1, keepdims=True), 1e-12)
    rule = compute_mel_threshold_midpoint_rule(runs[0]["val_labels"], ens9_probs, mel_idx=4)
    if rule["gate_passed"]:
        print(f"  Intervalo     : [{rule['interval'][0]:.2f}, {rule['interval'][1]:.2f}] ({rule['interval_points']} puntos)")
        print(f"  t provisional : {rule['selected_threshold']:.2f}")
    else:
        print("  Intervalo     : ninguno -> gate no alcanzado; decisión argmax")
    for label, m in (("val en t", rule["selected"]), ("val argmax", rule["argmax"])):
        print(
            f"  {label:<13} : acc={m['accuracy']:.4f}  bal_acc={m['balanced_accuracy']:.4f}  "
            f"macro_f1={m['macro_f1']:.4f}  mel_recall={m['mel_recall']:.4f}  "
            f"mel_prec={m['mel_precision']:.4f}  mel_spec={m['mel_specificity']:.4f}"
        )
    print("  NOTA: provisional. En --phase-e el intervalo y t definitivos se calculan con val re-predicho.")

    print("-" * 78)
    print("[6] Orden de escritura en --phase-e (ninguno se ejecuta en dry-run)")
    print(f"  0. {phase_e_rel}/val_repredicted/*.npy   (re-predicción de val; antes de test)")
    print(f"  1. {phase_e_rel}/preregistro.json (+ mel_operating_point.json)")
    print(f"  2. test: predicción única de las 15 corridas (test_*.npy/json por corrida) y {phase_e_rel}/ens9_test_*")
    print(f"  3. {phase_e_rel}/TEST_DONE.json")
    print("=" * 78)
    return {"guards": st, "primary_provisional": rule}


def main() -> int:
    parser = argparse.ArgumentParser(description="Runner de la suite experimental (Fases D y E)")
    parser.add_argument("--suite", default="main_v1", help="Nombre de la suite en config/suites/")
    parser.add_argument("--dry-run", action="store_true", help="Imprimir plan sin ejecutar")
    parser.add_argument("--report", action="store_true", help="Generar reporte consolidado de validación")
    parser.add_argument("--phase-e", action="store_true", help="Ejecutar Fase E (solo tras congelar tag)")
    parser.add_argument("--allow-cpu", action="store_true", help="Permitir entrenar en CPU")
    parser.add_argument("--epochs-override", type=int, default=None, help="Override de épocas (solo pruebas)")
    parser.add_argument("--force-retest", action="store_true", help="Permitir re-ejecutar Fase E con motivo")
    parser.add_argument("--retest-reason", type=str, default=None, help="Motivo obligatorio para --force-retest")
    args = parser.parse_args()

    suite_spec = load_suite_spec(args.suite)
    suite_name = suite_spec.get("suite", "main_v1")
    suite_dir = TRAINING_DIR / "experiments" / f"suite_{suite_name}"
    plan = build_execution_plan(suite_spec)

    if args.dry_run:
        if args.phase_e:
            print_phase_e_dry_run(suite_spec, suite_dir, repo_root=REPO_ROOT)
        else:
            print_dry_run(suite_spec, plan)
        return 0

    if args.report:
        suite_dir.mkdir(parents=True, exist_ok=True)
        generate_validation_report(suite_spec, suite_dir)
        return 0

    if args.phase_e:
        run_phase_e(
            suite_spec,
            suite_dir,
            repo_root=REPO_ROOT,
            force_retest=args.force_retest,
            retest_reason=args.retest_reason,
        )
        return 0

    import tensorflow as tf
    gpus = tf.config.list_physical_devices("GPU")
    if not gpus and not args.allow_cpu:
        print(
            "ERROR: No se detectó GPU y no se especificó --allow-cpu. Abortando suite.",
            file=sys.stderr,
        )
        return 1

    suite_dir.mkdir(parents=True, exist_ok=True)
    lock_path = suite_dir / ".suite.lock"
    with open(lock_path, "w", encoding="utf-8") as lock_file:
        if not _try_lock(lock_file):
            print(
                f"ERROR: Otra instancia de la suite ya posee el lock ({lock_path}).",
                file=sys.stderr,
            )
            return 1

        lock_file.write(f"pid={os.getpid()} started={datetime.now().isoformat()}\n")
        lock_file.flush()

        failures = []
        for idx, item in enumerate(plan, 1):
            run_subdir = item.get("run_subdir", item["arch"])
            print(
                f"\n>>> [{idx:02d}/{len(plan):02d}] Procesando {item['arch']} / {run_subdir} (seed={item['seed']})",
                flush=True,
            )
            try:
                execute_single_run(suite_dir, item, epochs_override=args.epochs_override)
            except Exception as exc:
                tb = traceback.format_exc()
                err_dir = suite_dir / run_subdir / f"seed{item['seed']}"
                err_dir.mkdir(parents=True, exist_ok=True)
                fail_payload = {
                    "arch": item["arch"],
                    "recipe": item["recipe"],
                    "run_subdir": run_subdir,
                    "seed": item["seed"],
                    "failed_at": datetime.now().isoformat(),
                    "error": str(exc),
                    "traceback": tb,
                }
                (err_dir / "FAILED.json").write_text(
                    json.dumps(fail_payload, indent=2), encoding="utf-8"
                )
                print(
                    f"[ERROR] Falló {run_subdir} seed{item['seed']}: {exc}\n{tb}",
                    file=sys.stderr,
                    flush=True,
                )
                failures.append(fail_payload)

        generate_validation_report(suite_spec, suite_dir)
        if failures:
            print(f"\nSuite finalizada con {len(failures)} fallos.", file=sys.stderr)
            return 1

    print(f"\nSuite finalizada exitosamente ({len(plan)}/{len(plan)} corridas completadas).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

