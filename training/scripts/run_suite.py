"""
Orquestador de la suite experimental multi-semilla (`main_v1`) — Fases D y E.

Comportamiento (Fase D):
- Ejecución secuencial con archivo de bloqueo (`fcntl.flock`).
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
2. ANTES de abrir `test`, usando solo `val_probs.npy`/`val_labels.npy`:
   - Calcula el punto de operación de MEL (`t` en [0.05, 0.60] paso 0.01) por modelo.
   - Evalúa TTA (4 flips) y ensemble (promedio de las 5 arquitecturas por semilla) en val.
   - Selecciona el modelo ganador por mayor media de `val_macro_f1` de la última época
     (desempate dentro de 1 std: más simple y rápido).
   - Persiste `phase_e/mel_operating_point.json`.
3. Evalúa `test` una sola vez (15 corridas + 3 ensembles), escribe `phase_e/TEST_DONE.json`
   y actualiza `docs/resultados/suite_main_v1.md`.
"""

import os
import sys
import copy
import json
import time
import fcntl
import shutil
import inspect
import argparse
import traceback
import subprocess
from datetime import datetime
from pathlib import Path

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

    plan = []
    if order == "seed_major":
        for seed in seeds:
            for item in runs:
                plan.append({
                    "arch": item["arch"],
                    "recipe": item["recipe"],
                    "seed": seed,
                    "protocol": protocol,
                })
    else:
        for item in runs:
            for seed in seeds:
                plan.append({
                    "arch": item["arch"],
                    "recipe": item["recipe"],
                    "seed": seed,
                    "protocol": protocol,
                })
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
        print(
            f"  [{idx:02d}/{len(plan):02d}] arch={item['arch']:<20} "
            f"seed={item['seed']}  recipe={item['recipe']}  "
            f"-> experiments/suite_{suite_spec['suite']}/{item['arch']}/seed{item['seed']}/"
        )
    print("-" * 72)
    print("Tiempo estimado total en RTX A4000 (15 corridas): ~3.0 - 4.0 horas")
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
        CosineWarmupSchedule,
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

    run_dir = suite_dir / arch / f"seed{seed}"
    done_file = run_dir / "DONE.json"
    if done_file.exists():
        print(f"[SKIP] {arch} seed{seed} ya cuenta con DONE.json", flush=True)
        return json.loads(done_file.read_text(encoding="utf-8"))

    run_dir.mkdir(parents=True, exist_ok=True)
    tf.keras.backend.clear_session()
    fix_seeds(seed)

    config = load_recipe_config(recipe_name)
    config["architecture"] = arch
    config["seed"] = seed
    config["verbose"] = 2
    config["experiments_dir"] = str(suite_dir / arch)

    split_conf = config.setdefault("split", {})
    split_conf["protocol"] = protocol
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

    input_shape = tuple(config.get("input_shape", [224, 224, 3]))
    build_kwargs = {"n_clinical": 0} if "n_clinical" in inspect.signature(builder.build).parameters else {}
    model = builder.build(input_shape, n_classes, **build_kwargs)
    base_model = builder.get_base_model(model)

    run_id = f"seed{seed}"
    split_hash = compute_file_hash(split_csv_path)
    y_val = np.concatenate([batch[1].numpy() for batch in val_ds])
    np.save(run_dir / "val_labels.npy", y_val)

    callbacks_conf = config.get("callbacks", {})
    is_scratch = base_model is None
    cb_p1_conf = _prepare_phase1_callbacks_conf(callbacks_conf, config, is_scratch=is_scratch)
    cb_p2_conf = _prepare_phase2_callbacks_conf(callbacks_conf, config)

    p1_rel_id = f"{run_id}/phase1"
    p2_rel_id = f"{run_id}/phase2"

    callbacks_p1 = build_callbacks(
        cb_p1_conf, p1_rel_id, experiments_dir=str(suite_dir / arch),
        val_ds=val_ds, y_val=y_val, mel_idx=mel_index
    )
    callbacks_p2 = build_callbacks(
        cb_p2_conf, p2_rel_id, experiments_dir=str(suite_dir / arch),
        val_ds=val_ds, y_val=y_val, mel_idx=mel_index
    )

    t_start = time.perf_counter()
    print(
        f"\n{'='*72}\n[START] arch={arch} | seed={seed} | recipe={recipe_name} "
        f"| {datetime.now().isoformat(timespec='seconds')}\n{'='*72}",
        flush=True,
    )

    trainer = Trainer(model, base_model, config, builder)
    histories = trainer.train(
        train_ds, val_ds,
        callbacks_phase1=callbacks_p1,
        callbacks_phase2=callbacks_p2,
        class_weight_dict=class_weight_dict,
        mel_class_index=mel_index,
    )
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
            custom_objects={
                "SparseClassRecall": SparseClassRecall,
                "CosineWarmupSchedule": CosineWarmupSchedule,
            },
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
        run_id=f"{arch}/seed{seed}",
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
            "checkpoint_path": str(top_best_ckpt.resolve()),
            "sec_per_epoch": sec_per_epoch,
            "elapsed_sec": elapsed_total,
        },
    )

    done_payload = {
        "arch": arch,
        "seed": seed,
        "recipe": recipe_name,
        "protocol": protocol,
        "completed_at": datetime.now().isoformat(),
        "git_commit": _get_git_head(),
        "split_hash": split_hash,
        "checkpoint_path": str(top_best_ckpt.resolve()),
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
        run_dir = suite_dir / arch / f"seed{seed}"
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
        report_md_path = REPO_ROOT / "docs" / "resultados" / f"suite_{suite_spec.get('suite', 'main_v1')}.md"
    report_md_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        f"# Resultados de la Suite `{suite_spec.get('suite', 'main_v1')}` — Resumen de Validación (Fase D)",
        "",
        f"- **Fecha de generación:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Commit Git:** `{_get_git_head()}`",
        f"- **Protocolo:** `{suite_spec.get('protocol', 'grouped')}` (`ham10000_grouped_seed42.csv`)",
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
        arch_order = [r["arch"] for r in suite_spec.get("runs", [])]
        for arch in arch_order:
            sub = df[df["arch"] == arch]
            if sub.empty:
                continue
            recipe = sub["recipe"].iloc[0]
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
        for arch in arch_order:
            sub = df[df["arch"] == arch]
            if sub.empty:
                continue
            n_pass = int(sub["gate_passed"].sum())
            gate_str = f"PASS ({n_pass}/{len(sub)})" if n_pass == len(sub) else f"FAIL ({n_pass}/{len(sub)})"
            lines.append(
                f"| `{arch}` | "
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
    head_commit = _get_git_head(repo_root)
    tag_commit = _get_tag_commit(required_tag, repo_root)
    if tag_commit is None:
        raise RuntimeError(
            f"Fase E bloqueada: no existe el tag git '{required_tag}'."
        )
    if tag_commit != head_commit:
        raise RuntimeError(
            f"Fase E bloqueada: el tag '{required_tag}' ({tag_commit[:8]}) "
            f"no apunta al HEAD actual ({head_commit[:8]})."
        )

    plan = build_execution_plan(suite_spec)
    missing_done = []
    for item in plan:
        done_path = suite_dir / item["arch"] / f"seed{item['seed']}" / "DONE.json"
        if not done_path.exists():
            missing_done.append(f"{item['arch']}/seed{item['seed']}")
    if missing_done:
        raise RuntimeError(
            f"Fase E bloqueada: faltan {len(missing_done)} archivos DONE.json: {missing_done}"
        )

    test_done_path = suite_dir / "phase_e" / "TEST_DONE.json"
    if test_done_path.exists():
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


def run_phase_e_validation_stage(
    suite_spec: dict,
    suite_dir: Path,
    eval_tta_fn=None,
) -> dict:
    """
    Ejecuta el paso 7.2 ANTES de abrir cualquier dato de test, usando únicamente
    `val_probs.npy` y `val_labels.npy`:
    - Punto de operación de MEL por corrida y modelo (t en 0.05..0.60, paso 0.01).
    - Evaluación de TTA (si está disponible) y ensemble de las 5 arquitecturas por semilla en val.
    - Selección del modelo ganador.
    - Guarda `phase_e/mel_operating_point.json`.
    """
    from src.evaluation.metrics import sweep_mel_operating_point, compute_metrics_from_arrays
    from src.data.dataset_loader import CLASS_ORDER

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    plan = build_execution_plan(suite_spec)

    per_run_operating_points = {}
    val_probs_by_seed_arch = {}
    val_labels_ref = None
    rows_for_winner = []

    for item in plan:
        arch = item["arch"]
        seed = int(item["seed"])
        run_dir = suite_dir / arch / f"seed{seed}"
        done = json.loads((run_dir / "DONE.json").read_text(encoding="utf-8"))
        val_probs = np.load(run_dir / "val_probs.npy")
        val_labels = np.load(run_dir / "val_labels.npy")
        val_labels_ref = val_labels

        sweep_res = sweep_mel_operating_point(val_labels, val_probs, mel_idx=4)
        tta_improved = False
        tta_macro_f1 = None
        if eval_tta_fn is not None:
            tta_probs = eval_tta_fn(arch, seed, run_dir)
            if tta_probs is not None:
                np.save(run_dir / "val_tta_probs.npy", tta_probs)
                tta_summary, _, _, _ = compute_metrics_from_arrays(
                    val_labels, tta_probs, label_map, mel_class_index=4, bootstrap_samples=0
                )
                tta_macro_f1 = float(tta_summary["macro_f1"])
                tta_improved = bool(tta_macro_f1 > sweep_res["argmax"]["macro_f1"])

        key = f"{arch}/seed{seed}"
        per_run_operating_points[key] = {
            "arch": arch,
            "seed": seed,
            "gate_passed": sweep_res["gate_passed"],
            "selected_threshold": sweep_res["selected"]["threshold"],
            "selected_val_metrics": sweep_res["selected"],
            "argmax_val_metrics": sweep_res["argmax"],
            "frontier": sweep_res["frontier"],
            "tta_improved": tta_improved,
            "tta_val_macro_f1": tta_macro_f1,
            "sweep_table": sweep_res["sweep_table"],
        }
        val_probs_by_seed_arch.setdefault(seed, {})[arch] = val_probs
        rows_for_winner.append({
            "arch": arch,
            "seed": seed,
            "last_macro_f1": done["val_last_epoch"]["macro_f1"],
            "best_macro_f1": done["val_best_ckpt"]["macro_f1"],
            "total_params": done["total_params"],
            "sec_per_epoch": done["sec_per_epoch"],
        })

    # Ensemble por semilla en validación
    ensembles_val = {}
    for seed, arch_dict in sorted(val_probs_by_seed_arch.items()):
        avg_probs = np.mean(list(arch_dict.values()), axis=0)
        ens_sweep = sweep_mel_operating_point(val_labels_ref, avg_probs, mel_idx=4)
        best_single_f1 = max(
            per_run_operating_points[f"{a}/seed{seed}"]["argmax_val_metrics"]["macro_f1"]
            for a in arch_dict
        )
        ensembles_val[f"seed{seed}"] = {
            "seed": seed,
            "argmax": ens_sweep["argmax"],
            "selected": ens_sweep["selected"],
            "gate_passed": ens_sweep["gate_passed"],
            "improves_over_best_single": bool(ens_sweep["argmax"]["macro_f1"] > best_single_f1),
        }

    winner_info = select_winner_architecture(pd.DataFrame(rows_for_winner))
    phase_e_dir = suite_dir / "phase_e"
    phase_e_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        "generated_at": datetime.now().isoformat(),
        "winner": winner_info,
        "runs": per_run_operating_points,
        "ensembles_val": ensembles_val,
    }
    (phase_e_dir / "mel_operating_point.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    return payload


def run_phase_e(
    suite_spec: dict,
    suite_dir: Path,
    repo_root: Path = REPO_ROOT,
    force_retest: bool = False,
    retest_reason: str | None = None,
    test_evaluator_fn=None,
) -> dict:
    """
    Ejecuta la Fase E completa respetando el orden estricto:
    1. Verificar guardas (`verify_phase_e_guards`).
    2. Ejecutar etapa de validación (`run_phase_e_validation_stage`) y persistir `mel_operating_point.json`.
    3. Evaluar `test` una sola vez (15 corridas + 3 ensembles) y escribir `phase_e/TEST_DONE.json`.
    """
    guards = verify_phase_e_guards(
        suite_spec,
        suite_dir,
        repo_root=repo_root,
        force_retest=force_retest,
        retest_reason=retest_reason,
    )

    # Paso 2: Solo validación (ANTES de cargar cualquier dato de test)
    val_stage = run_phase_e_validation_stage(suite_spec, suite_dir)

    # Paso 3: Evaluar test una sola vez
    if test_evaluator_fn is not None:
        test_results = test_evaluator_fn(suite_spec, suite_dir, val_stage)
    else:
        test_results = _evaluate_suite_on_real_test(suite_spec, suite_dir, val_stage)

    test_done_payload = {
        "completed_at": datetime.now().isoformat(),
        "guards": guards,
        "winner": val_stage["winner"],
        "test_results": test_results,
    }
    phase_e_dir = suite_dir / "phase_e"
    (phase_e_dir / "TEST_DONE.json").write_text(
        json.dumps(test_done_payload, indent=2), encoding="utf-8"
    )
    return test_done_payload


def _evaluate_suite_on_real_test(suite_spec: dict, suite_dir: Path, val_stage: dict) -> dict:
    import tensorflow as tf
    from train import _build_registry
    from src.data.dataset_loader import DatasetLoader, CLASS_ORDER
    from src.training.trainer import SparseClassRecall, CosineWarmupSchedule
    from src.evaluation.metrics import (
        _collect_predictions,
        apply_mel_threshold,
        compute_metrics_from_arrays,
    )

    label_map = {cls: idx for idx, cls in enumerate(CLASS_ORDER)}
    mel_idx = label_map["mel"]
    registry = _build_registry()
    plan = build_execution_plan(suite_spec)

    runs_test = {}
    test_probs_by_seed_arch = {}
    test_labels_ref = None

    for item in plan:
        arch = item["arch"]
        seed = int(item["seed"])
        recipe_name = item["recipe"]
        run_dir = suite_dir / arch / f"seed{seed}"
        key = f"{arch}/seed{seed}"
        op_info = val_stage["runs"][key]

        config = load_recipe_config(recipe_name)
        config["architecture"] = arch
        config["seed"] = seed
        config["data_dir"] = str((TRAINING_DIR / config["data_dir"]).resolve())
        config["metadata_csv"] = str((TRAINING_DIR / config["metadata_csv"]).resolve())
        config["split"]["csv"] = str((TRAINING_DIR / config["split"]["csv"]).resolve())

        builder = registry.get(arch)
        loader = DatasetLoader(config, builder.get_preprocess_fn())
        _, _, test_ds = loader.build()

        ckpt_path = run_dir / "best_model.keras"
        tf.keras.backend.clear_session()
        model = tf.keras.models.load_model(
            ckpt_path,
            custom_objects={
                "SparseClassRecall": SparseClassRecall,
                "CosineWarmupSchedule": CosineWarmupSchedule,
            },
        )

        use_tta = bool(op_info.get("tta_improved", False))
        y_test, test_probs = _collect_predictions(model, test_ds, tta=use_tta)
        test_labels_ref = y_test
        np.save(run_dir / "test_probs.npy", test_probs)
        np.save(run_dir / "test_labels.npy", y_test)
        test_probs_by_seed_arch.setdefault(seed, {})[arch] = test_probs

        # Métricas en test con argmax puro y con punto de operación MEL
        argmax_summary, _, _, _ = compute_metrics_from_arrays(
            y_test, test_probs, label_map, mel_class_index=mel_idx, bootstrap_samples=1000, seed=seed
        )
        t_val = float(op_info["selected_threshold"])
        op_preds = apply_mel_threshold(test_probs, t_val, mel_idx=mel_idx)
        op_summary, report_txt, cm, norm_cm = compute_metrics_from_arrays(
            y_test, test_probs, label_map, mel_class_index=mel_idx,
            y_pred=op_preds, bootstrap_samples=1000, seed=seed
        )

        (run_dir / "test_summary_argmax.json").write_text(json.dumps(argmax_summary, indent=2), encoding="utf-8")
        (run_dir / "test_summary_operating_point.json").write_text(json.dumps(op_summary, indent=2), encoding="utf-8")
        (run_dir / "test_classification_report.txt").write_text(report_txt, encoding="utf-8")
        np.savetxt(run_dir / "test_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
        np.savetxt(run_dir / "test_confusion_matrix_normalized.csv", norm_cm, delimiter=",")

        runs_test[key] = {
            "arch": arch,
            "seed": seed,
            "threshold_applied": t_val,
            "tta_used": use_tta,
            "argmax": argmax_summary,
            "operating_point": op_summary,
        }

    ensembles_test = {}
    for seed, arch_dict in sorted(test_probs_by_seed_arch.items()):
        avg_probs = np.mean(list(arch_dict.values()), axis=0)
        ens_argmax, _, _, _ = compute_metrics_from_arrays(
            test_labels_ref, avg_probs, label_map, mel_class_index=mel_idx, bootstrap_samples=1000, seed=seed
        )
        t_ens = float(val_stage["ensembles_val"][f"seed{seed}"]["selected"]["threshold"])
        ens_preds = apply_mel_threshold(avg_probs, t_ens, mel_idx=mel_idx)
        ens_op, _, _, _ = compute_metrics_from_arrays(
            test_labels_ref, avg_probs, label_map, mel_class_index=mel_idx,
            y_pred=ens_preds, bootstrap_samples=1000, seed=seed
        )
        ensembles_test[f"seed{seed}"] = {
            "seed": seed,
            "threshold_applied": t_ens,
            "argmax": ens_argmax,
            "operating_point": ens_op,
        }

    return {"runs": runs_test, "ensembles": ensembles_test}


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
        try:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(
                f"ERROR: Otra instancia de la suite ya posee el lock ({lock_path}).",
                file=sys.stderr,
            )
            return 1

        lock_file.write(f"pid={os.getpid()} started={datetime.now().isoformat()}\n")
        lock_file.flush()

        failures = []
        for idx, item in enumerate(plan, 1):
            print(
                f"\n>>> [{idx:02d}/{len(plan):02d}] Procesando {item['arch']} (seed={item['seed']})",
                flush=True,
            )
            try:
                execute_single_run(suite_dir, item, epochs_override=args.epochs_override)
            except Exception as exc:
                tb = traceback.format_exc()
                err_dir = suite_dir / item["arch"] / f"seed{item['seed']}"
                err_dir.mkdir(parents=True, exist_ok=True)
                fail_payload = {
                    "arch": item["arch"],
                    "seed": item["seed"],
                    "failed_at": datetime.now().isoformat(),
                    "error": str(exc),
                    "traceback": tb,
                }
                (err_dir / "FAILED.json").write_text(
                    json.dumps(fail_payload, indent=2), encoding="utf-8"
                )
                print(
                    f"[ERROR] Falló {item['arch']} seed{item['seed']}: {exc}\n{tb}",
                    file=sys.stderr,
                    flush=True,
                )
                failures.append(fail_payload)

        generate_validation_report(suite_spec, suite_dir)
        if failures:
            print(f"\nSuite finalizada con {len(failures)} fallos.", file=sys.stderr)
            return 1

    print("\nSuite finalizada exitosamente (15/15 corridas completadas).", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

