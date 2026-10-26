"""Run D1-D6 diagnostics for the completed E1_B checkpoint using validation only."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

TRAINING_DIR = Path(__file__).resolve().parents[1]
PROJECT_ROOT = TRAINING_DIR.parent
sys.path.insert(0, str(TRAINING_DIR))

from src.data.class_weights import compute_weights
from src.data.dataset_loader import DatasetLoader
from src.models import densenet121_builder
from src.training.trainer import SparseClassRecall
from src.training.loss_functions import SparseFocalLoss


def _json_default(value):
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _collect(model, dataset):
    labels, probs, weights = [], [], []
    for batch in dataset:
        inputs, target = batch[:2]
        probs.append(model.predict(inputs, verbose=0))
        labels.extend(target.numpy())
        if len(batch) > 2:
            weights.extend(batch[2].numpy())
    return (
        np.asarray(labels, dtype=np.int32),
        np.concatenate(probs, axis=0),
        np.asarray(weights, dtype=np.float32) if weights else None,
    )


def _metrics(labels, probs, mel_idx=4):
    pred = np.argmax(probs, axis=1)
    return {
        "accuracy": float(accuracy_score(labels, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(labels, pred)),
        "macro_f1": float(f1_score(labels, pred, average="macro", zero_division=0)),
        "mel_recall": float(recall_score(labels == mel_idx, pred == mel_idx, zero_division=0)),
    }


def _stats(batch):
    images = batch[0][0] if isinstance(batch[0], (tuple, list)) else batch[0]
    array = images.numpy()
    return {
        name: {
            "min": float(np.min(array[:, :, :, index])),
            "max": float(np.max(array[:, :, :, index])),
            "mean": float(np.mean(array[:, :, :, index])),
            "std": float(np.std(array[:, :, :, index])),
        }
        for index, name in enumerate(("R", "G", "B"))
    }


def _save_grid(batch, label_map, path):
    images = batch[0][0] if isinstance(batch[0], (tuple, list)) else batch[0]
    labels = batch[1].numpy()
    images = images.numpy()[:16]
    labels = labels[:16]
    fig, axes = plt.subplots(4, 4, figsize=(12, 12))
    for index, ax in enumerate(axes.flat):
        image = images[index]
        image = (image - image.min()) / max(image.max() - image.min(), 1e-6)
        ax.imshow(image)
        ax.set_title(label_map.get(int(labels[index]), str(labels[index])))
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _phase_diagnostics(run_dir, model, val_ds, labels, label_map):
    rows = []
    for phase in ("phase1", "phase2"):
        phase_dir = run_dir.parent / f"{run_dir.name}_{phase}"
        log_path = phase_dir / "training_log.csv"
        model_path = phase_dir / "best_model.keras"
        if not log_path.exists():
            continue
        log = pd.read_csv(log_path)
        log.insert(0, "phase", phase)
        rows.append(log)
        if model_path.exists():
            checkpoint = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    "SparseClassRecall": SparseClassRecall,
                    "SparseFocalLoss": SparseFocalLoss,
                },
            )
            checkpoint_labels, checkpoint_probs, _ = _collect(checkpoint, val_ds)
            checkpoint_f1 = f1_score(
                checkpoint_labels, np.argmax(checkpoint_probs, axis=1),
                average="macro", zero_division=0,
            )
            logged = float(log["val_macro_f1"].max())
            rows[-1]["checkpoint_val_macro_f1"] = checkpoint_f1
            rows[-1]["checkpoint_vs_log_delta"] = checkpoint_f1 - logged
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _prior_correction(labels, probs, weights):
    rows = []
    for alpha in (0, 0.25, 0.5, 0.75, 1):
        corrected = probs * np.power(np.maximum(weights, 1e-12), -alpha)
        corrected /= corrected.sum(axis=1, keepdims=True)
        result = _metrics(labels, corrected)
        result["alpha"] = alpha
        rows.append(result)
    return pd.DataFrame(rows)


def _markdown_table(frame):
    if frame.empty:
        return "No hay datos."
    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="experiments/densenet121_20261022_170402")
    parser.add_argument("--output-dir", default="experiments/diag_E1B")
    args = parser.parse_args()

    run_dir = TRAINING_DIR / args.run_dir
    if not run_dir.exists():
        raise FileNotFoundError(run_dir)
    output = TRAINING_DIR / args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    with (run_dir / "run_config.json").open(encoding="utf-8") as handle:
        run_config = json.load(handle)
    config = run_config["config"]
    config["split"]["protocol"] = "grouped"
    config["split"]["csv"] = "splits/ham10000_grouped_seed42.csv"

    loader = DatasetLoader(config, densenet121_builder.get_preprocess_fn())
    train_df, val_df, test_df = loader._load_preprocessing()
    loader._train_labels = train_df["label_idx"].values
    weights_mode = config["class_weights"]["mode"]
    weights = np.asarray([
        compute_weights(loader._train_labels, weights_mode, len(loader.label_map))[i]
        for i in range(len(loader.label_map))
    ], dtype=np.float32)
    train_ds = loader._build_dataset(
        train_df, config["batch_size"], shuffle=False, augment=False,
        sample_weights=weights,
    )
    val_ds = loader._build_dataset(val_df, config["batch_size"], shuffle=False, augment=False)
    train_aug_ds = loader._build_dataset(
        train_df, config["batch_size"], shuffle=False, augment=True,
        sample_weights=weights,
    )

    model_path = run_dir.parent / f"{run_dir.name}_phase2" / "best_model.keras"
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={"SparseClassRecall": SparseClassRecall, "SparseFocalLoss": SparseFocalLoss},
    )
    train_labels, train_probs, train_sample_weights = _collect(model, train_ds)
    val_labels, val_probs, _ = _collect(model, val_ds)
    np.save(output / "val_probs.npy", val_probs)
    np.save(output / "val_labels.npy", val_labels)

    effective = {
        "run_id": run_config["run_id"],
        "protocol": run_config.get("protocol"),
        "split_hash": run_config.get("split_hash"),
        "loss": {
            "configured": config.get("loss"),
            "effective": "SparseCategoricalCrossentropy",
            "focal_gamma": config.get("focal_gamma"),
            "focal_active": config.get("loss") in ("focal", "sparse_focal"),
        },
        "class_weights": {"mode": weights_mode, "vector": weights},
        "optimizer": {
            "phase1": {"name": "Adam", "learning_rate": config["phase1"]["learning_rate"], "clipnorm": 1.0},
            "phase2": {"name": "Adam", "learning_rate": config["phase2"]["learning_rate"], "clipnorm": 1.0},
        },
        "callbacks": config["callbacks"],
        "callback_file_mtime": datetime.fromtimestamp(
            (TRAINING_DIR / "src/training/callbacks.py").stat().st_mtime
        ).isoformat(),
        "label_map": loader.label_map,
        "counts": {"train": len(train_df), "val": len(val_df), "test": len(test_df)},
        "checkpoint_parameters": {
            "total": int(model.count_params()),
            "trainable": int(np.sum([np.prod(variable.shape) for variable in model.trainable_variables])),
        },
    }
    (output / "effective_config.json").write_text(
        json.dumps(effective, indent=2, default=_json_default), encoding="utf-8"
    )

    phase_log = _phase_diagnostics(run_dir, model, val_ds, val_labels, loader.label_map)
    phase_log.to_csv(output / "phase_logs.csv", index=False)

    train_batch = next(iter(train_ds))
    val_batch = next(iter(val_ds))
    aug_batch = next(iter(train_aug_ds))
    input_stats = {"train": _stats(train_batch), "train_post_augmentation": _stats(aug_batch), "val": _stats(val_batch)}
    (output / "input_stats.json").write_text(json.dumps(input_stats, indent=2), encoding="utf-8")
    _save_grid(aug_batch, {v: k for k, v in loader.label_map.items()}, output / "train_post_augmentation_grid.png")

    first_path = Path(train_df.iloc[0]["path"])
    pil = np.asarray(Image.open(first_path).convert("RGB"), dtype=np.float32)
    raw = tf.io.decode_png(tf.io.read_file(str(first_path)), channels=3).numpy().astype(np.float32)
    channel_check = {"same_rgb": bool(np.array_equal(pil, raw)), "max_abs_difference": float(np.max(np.abs(pil - raw)))}
    sample_rows = val_df.head(20)[["path", "label", "label_idx", "image_id"]].to_dict("records")
    label_check = {
        "samples": sample_rows,
        "all_indices_match_label_map": all(loader.label_map[row["label"]] == row["label_idx"] for row in sample_rows),
        "sample_weights_match_vector": bool(np.allclose(train_sample_weights, weights[train_labels])),
    }
    (output / "input_checks.json").write_text(
        json.dumps({"rgb": channel_check, "labels": label_check}, indent=2, default=_json_default),
        encoding="utf-8",
    )

    train_metrics = _metrics(train_labels, train_probs)
    val_metrics = _metrics(val_labels, val_probs)
    pred = np.argmax(val_probs, axis=1)
    cm = confusion_matrix(val_labels, pred, labels=list(range(len(loader.label_map))))
    np.savetxt(output / "val_confusion_matrix.csv", cm, fmt="%d", delimiter=",")
    np.savetxt(output / "val_confusion_matrix_normalized.csv", cm / np.maximum(cm.sum(axis=1, keepdims=True), 1), delimiter=",")
    report = classification_report(
        val_labels, pred, labels=list(range(len(loader.label_map))),
        target_names=[k for k, _ in sorted(loader.label_map.items(), key=lambda item: item[1])],
        digits=4, zero_division=0,
    )
    (output / "val_classification_report.txt").write_text(report, encoding="utf-8")
    prior = _prior_correction(val_labels, val_probs, weights)
    prior.to_csv(output / "prior_correction.csv", index=False)

    pred_distribution = pd.DataFrame({
        "class": list(loader.label_map),
        "real_pct": [float(np.mean(val_labels == i)) for i in range(len(loader.label_map))],
        "pred_pct": [float(np.mean(pred == i)) for i in range(len(loader.label_map))],
    })
    pred_distribution.to_csv(output / "prediction_distribution.csv", index=False)

    report_md = [
        "# REPORTE — Diagnóstico E1_B",
        "",
        "Diagnóstico ejecutado exclusivamente sobre validation; no se evaluó test.",
        "",
        "## D1 — Configuración efectiva",
        "",
        "```json",
        json.dumps(effective, indent=2, default=_json_default),
        "```",
        "",
        "## D2 — Logs y callbacks",
        "",
        _markdown_table(phase_log),
        "",
        "## D3 — Entradas",
        "",
        json.dumps({"stats": input_stats, "checks": {"rgb": channel_check, "labels": label_check}}, indent=2, default=_json_default),
        "",
        "La grilla post-aumentación está en `train_post_augmentation_grid.png`.",
        "",
        "## D4 — Train vs validation, sin aumento",
        "",
        _markdown_table(pd.DataFrame([{"split": "train", **train_metrics}, {"split": "val", **val_metrics}])),
        "",
        "## D5 — Reparto de predicciones",
        "",
        _markdown_table(pred_distribution),
        "",
        "Classification report completo: `val_classification_report.txt`.",
        "",
        "## D6 — Corrección posterior de priors",
        "",
        _markdown_table(prior),
        "",
        "## Causa y decisión",
        "",
        "El diagnóstico debe interpretarse con los artefactos anteriores. No se ejecutaron r1/r2 ni ningún experimento E2–E7.",
    ]
    (output / "REPORTE.md").write_text("\n".join(report_md) + "\n", encoding="utf-8")
    print("\n".join(report_md))


if __name__ == "__main__":
    main()
