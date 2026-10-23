"""Run D7-D9 from the E1_B diagnostic addendum using validation only."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    recall_score,
    roc_auc_score,
)

TRAINING_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TRAINING_DIR))

from src.data.dataset_loader import DatasetLoader
from src.models import densenet121_builder
from src.training.loss_functions import SparseFocalLoss
from src.training.trainer import SparseClassRecall


def collect(model, dataset):
    labels, probabilities = [], []
    for batch in dataset:
        inputs, target = batch[:2]
        probabilities.append(model.predict(inputs, verbose=0))
        labels.extend(target.numpy())
    return np.asarray(labels), np.concatenate(probabilities, axis=0)


def validation_metrics(model, val_ds, mel_idx):
    labels, probabilities = collect(model, val_ds)
    predictions = np.argmax(probabilities, axis=1)
    one_hot = tf.keras.utils.to_categorical(
        labels, num_classes=probabilities.shape[1]
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_f1": float(f1_score(
            labels, predictions, average="macro", zero_division=0
        )),
        "mel_recall": float(recall_score(
            labels == mel_idx, predictions == mel_idx, zero_division=0
        )),
        "macro_auc": float(roc_auc_score(
            one_hot, probabilities, average="macro", multi_class="ovr"
        )),
        "mel_auc": float(roc_auc_score(
            labels == mel_idx, probabilities[:, mel_idx]
        )),
    }


def run_d8(loader, train_df, phase1_path, output_dir):
    """Overfit 256 unweighted images and record backbone gradients."""
    train_df = train_df.sample(n=256, random_state=42).reset_index(drop=True)
    ds = loader._build_dataset(
        train_df,
        batch_size=32,
        shuffle=False,
        augment=False,
        sample_weights=None,
    )
    model = tf.keras.models.load_model(
        phase1_path,
        custom_objects={
            "SparseClassRecall": SparseClassRecall,
            "SparseFocalLoss": SparseFocalLoss,
        },
    )
    base = densenet121_builder.get_base_model(model)
    base.trainable = True
    for layer in base.layers:
        layer.trainable = not isinstance(layer, tf.keras.layers.BatchNormalization)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=[tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")],
    )

    candidate_variables = [
        variable for variable in model.trainable_variables
        if len(variable.shape) == 4
    ]
    if len(candidate_variables) < 3:
        raise RuntimeError(
            "D8 no encontró tres variables convolucionales entrenables."
        )
    selected = {
        "first_conv": candidate_variables[0],
        "middle_conv": candidate_variables[len(candidate_variables) // 2],
        "last_conv": candidate_variables[-1],
    }
    batch = next(iter(ds))
    with tf.GradientTape() as tape:
        predictions = model(batch[0], training=True)
        loss = tf.keras.losses.sparse_categorical_crossentropy(
            batch[1], predictions
        )
        loss = tf.reduce_mean(loss)
    gradients = tape.gradient(loss, list(selected.values()))
    gradient_means = {
        name: float(tf.reduce_mean(tf.abs(gradient)).numpy())
        for name, gradient in zip(selected, gradients)
        if gradient is not None
    }

    history = model.fit(ds, epochs=60, verbose=0)
    train_result = model.evaluate(ds, return_dict=True, verbose=0)
    result = {
        "epochs": len(history.history["loss"]),
        "final_train_accuracy": float(train_result["accuracy"]),
        "final_train_loss": float(train_result["loss"]),
        "gradient_mean_abs_first_batch": gradient_means,
        "passed_accuracy": bool(train_result["accuracy"] >= 0.98),
        "passed_gradients": bool(
            len(gradient_means) == 3
            and all(value > 1e-8 for value in gradient_means.values())
        ),
    }
    (output_dir / "d8_overfit.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="experiments/densenet121_20261022_170402")
    parser.add_argument("--output-dir", default="experiments/diag_E1B")
    args = parser.parse_args()

    run_dir = TRAINING_DIR / args.run_dir
    output_dir = TRAINING_DIR / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "run_config.json").open(encoding="utf-8") as handle:
        run_config = json.load(handle)
    config = run_config["config"]
    config["split"] = {
        **config["split"],
        "protocol": "grouped",
        "csv": "splits/ham10000_grouped_seed42.csv",
    }
    loader = DatasetLoader(config, densenet121_builder.get_preprocess_fn())
    train_df, val_df, _ = loader._load_preprocessing()
    loader._train_labels = train_df["label_idx"].values
    val_ds = loader._build_dataset(
        val_df, config["batch_size"], shuffle=False, augment=False
    )

    phase_paths = {
        "phase1": run_dir.parent / f"{run_dir.name}_phase1" / "best_model.keras",
        "phase2": run_dir.parent / f"{run_dir.name}_phase2" / "best_model.keras",
    }
    d7 = {}
    for phase, path in phase_paths.items():
        model = tf.keras.models.load_model(
            path,
            custom_objects={
                "SparseClassRecall": SparseClassRecall,
                "SparseFocalLoss": SparseFocalLoss,
            },
        )
        d7[phase] = {
            "checkpoint_path": str(path),
            **validation_metrics(model, val_ds, loader.mel_class_index),
        }

    logs = []
    for phase in ("phase1", "phase2"):
        path = run_dir.parent / f"{run_dir.name}_{phase}" / "training_log.csv"
        frame = pd.read_csv(path)
        frame.insert(0, "phase", phase)
        logs.append(frame)
    phase_logs = pd.concat(logs, ignore_index=True)
    checkpoints = {
        phase: int(frame["val_macro_f1"].idxmax())
        for phase, frame in phase_logs.groupby("phase")
    }
    selected_epochs = []
    for phase, frame in phase_logs.groupby("phase"):
        frame = frame.reset_index(drop=True)
        for epoch_number in (5, 10, 15):
            if epoch_number <= len(frame):
                row = frame.iloc[epoch_number - 1]
                selected_epochs.append({
                    "phase": phase,
                    "epoch": epoch_number,
                    "train_acc": row["accuracy"],
                    "val_acc": row["val_accuracy"],
                    "train_loss": row["loss"],
                    "learning_rate": row["learning_rate"],
                })
        row = frame.iloc[-1]
        selected_epochs.append({
            "phase": phase,
            "epoch": int(row["epoch"]) + 1,
            "train_acc": row["accuracy"],
            "val_acc": row["val_accuracy"],
            "train_loss": row["loss"],
            "learning_rate": row["learning_rate"],
            "final": True,
        })
    d9 = {
        "best_epoch_zero_based": checkpoints,
        "snapshots": selected_epochs,
        "loss_at_lr_decay": phase_logs.loc[
            phase_logs["learning_rate"].diff().fillna(0) < 0,
            ["phase", "epoch", "learning_rate", "loss"],
        ].to_dict("records"),
    }
    phase_logs.to_csv(output_dir / "phase_logs_adenda.csv", index=False)
    (output_dir / "d7_checkpoints.json").write_text(
        json.dumps(d7, indent=2), encoding="utf-8"
    )
    (output_dir / "d9_curves.json").write_text(
        json.dumps(d9, indent=2, default=lambda value: value.item()), encoding="utf-8"
    )

    d8 = run_d8(
        loader,
        train_df,
        phase_paths["phase1"],
        output_dir,
    )
    report = [
        "# Adenda v1.2 — D7-D9",
        "",
        "Todos los diagnósticos de esta adenda usan validation; D8 usa únicamente 256 filas de train.",
        "",
        "## D7 — Checkpoints en validation",
        "",
        "| Fase | Checkpoint | Accuracy | Balanced accuracy | Macro-F1 | MEL recall | Macro AUC | MEL AUC |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for phase, metrics in d7.items():
        report.append(
            f"| {phase} | `{metrics['checkpoint_path']}` | "
            f"{metrics['accuracy']:.6f} | {metrics['balanced_accuracy']:.6f} | "
            f"{metrics['macro_f1']:.6f} | {metrics['mel_recall']:.6f} | "
            f"{metrics['macro_auc']:.6f} | {metrics['mel_auc']:.6f} |"
        )
    report += [
        "",
        "## D8 — Sobreajuste controlado",
        "",
        "```json",
        json.dumps(d8, indent=2),
        "```",
        "",
        "## D9 — Curvas",
        "",
        "```json",
        json.dumps(d9, indent=2, default=lambda value: value.item()),
        "```",
    ]
    (output_dir / "REPORTE_ADENDA.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    print("\n".join(report))


if __name__ == "__main__":
    main()
