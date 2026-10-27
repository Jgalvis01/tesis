"""
Evaluación post-entrenamiento y cálculo de métricas clínicas y macro.

Por defecto evalúa con `argmax` puro. El umbral MEL, TTA y la corrección de priors
solo se activan por flag y quedan registrados en `summary.json` (`checkpoint_path`,
`mel_threshold`, `tta`, `prior_alpha`).
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    balanced_accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score,
)


def apply_prior_correction(
    y_proba: np.ndarray,
    class_weights_vector: np.ndarray | None,
    alpha: float = 0.0,
) -> np.ndarray:
    """Calcula p'_c ∝ p_c * w_c^(-alpha) normalizando por fila."""
    probs = np.asarray(y_proba, dtype=np.float64)
    if alpha == 0.0 or class_weights_vector is None:
        return probs
    w = np.asarray(class_weights_vector, dtype=np.float64)
    factors = np.power(np.maximum(w, 1e-12), -float(alpha))
    adjusted = probs * factors[None, :]
    denom = np.sum(adjusted, axis=1, keepdims=True)
    return adjusted / np.maximum(denom, 1e-12)


def apply_mel_threshold(y_proba: np.ndarray, threshold: float, mel_idx: int = 4) -> np.ndarray:
    """
    Regla de punto de operación de melanoma (Fase E):
    pred = MEL si p_mel >= t; si no, argmax del resto de clases.
    """
    probabilities = np.asarray(y_proba)
    n_samples, n_classes = probabilities.shape
    other_probs = probabilities.copy()
    other_probs[:, mel_idx] = -1.0
    predictions = np.argmax(other_probs, axis=1)
    mel_mask = probabilities[:, mel_idx] >= float(threshold)
    predictions[mel_mask] = mel_idx
    return predictions


def sweep_mel_operating_point(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    mel_idx: int = 4,
    sweep: np.ndarray | None = None,
    gate_thresholds: dict | None = None,
) -> dict:
    """
    Barre t de 0.05 a 0.60 en pasos de 0.01 sobre validación:
    `pred = MEL si p_mel >= t; si no, argmax del resto`.
    Selecciona entre los t que cumplen los 4 criterios del gate el de mayor Macro-F1
    (desempate: mayor recall de MEL). Si ninguno cumple, reporta la frontera:
    mayor recall de MEL con accuracy >= 0.80 y con accuracy >= 0.78, sin alterar el gate.
    """
    if sweep is None:
        sweep = np.round(np.arange(0.05, 0.6001, 0.01), 2)
    if gate_thresholds is None:
        gate_thresholds = {
            "accuracy": 0.80,
            "balanced_accuracy": 0.65,
            "macro_f1": 0.65,
            "mel_recall": 0.65,
        }

    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(y_proba, dtype=np.float64)
    n_classes = probabilities.shape[1]
    class_indices = list(range(n_classes))

    table = []
    passing_candidates = []
    for t in sweep:
        preds = apply_mel_threshold(probabilities, float(t), mel_idx=mel_idx)
        acc = float(accuracy_score(y_true, preds))
        bal_acc = float(balanced_accuracy_score(y_true, preds))
        macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
        mel_rec = float(recall_score(y_true == mel_idx, preds == mel_idx, zero_division=0))
        mel_prec = float(precision_score(y_true == mel_idx, preds == mel_idx, zero_division=0))
        cm = confusion_matrix(y_true, preds, labels=class_indices)
        spec = float(_specificity_by_class(cm)[mel_idx])

        passes_gate = (
            acc >= gate_thresholds["accuracy"]
            and bal_acc >= gate_thresholds["balanced_accuracy"]
            and macro_f1 >= gate_thresholds["macro_f1"]
            and mel_rec >= gate_thresholds["mel_recall"]
        )
        row = {
            "threshold": float(t),
            "accuracy": acc,
            "balanced_accuracy": bal_acc,
            "macro_f1": macro_f1,
            "mel_recall": mel_rec,
            "mel_precision": mel_prec,
            "mel_specificity": spec,
            "passes_gate": bool(passes_gate),
        }
        table.append(row)
        if passes_gate:
            passing_candidates.append(row)

    # Métricas base con argmax puro
    argmax_preds = np.argmax(probabilities, axis=1)
    argmax_cm = confusion_matrix(y_true, argmax_preds, labels=class_indices)
    argmax_metrics = {
        "accuracy": float(accuracy_score(y_true, argmax_preds)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, argmax_preds)),
        "macro_f1": float(f1_score(y_true, argmax_preds, average="macro", zero_division=0)),
        "mel_recall": float(recall_score(y_true == mel_idx, argmax_preds == mel_idx, zero_division=0)),
        "mel_precision": float(precision_score(y_true == mel_idx, argmax_preds == mel_idx, zero_division=0)),
        "mel_specificity": float(_specificity_by_class(argmax_cm)[mel_idx]),
    }

    best_passing = None
    if passing_candidates:
        best_passing = max(
            passing_candidates,
            key=lambda r: (r["macro_f1"], r["mel_recall"], r["accuracy"]),
        )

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

    chosen = best_passing if best_passing is not None else (best_frontier_80 or best_frontier_78 or table[0])
    return {
        "gate_passed": best_passing is not None,
        "selected": chosen,
        "argmax": argmax_metrics,
        "frontier": {
            "acc_ge_080": best_frontier_80,
            "acc_ge_078": best_frontier_78,
        },
        "sweep_table": table,
    }


def optimize_mel_threshold(
    y_true, y_proba, mel_idx=4, min_recall=0.65, sweep=None
):
    res = sweep_mel_operating_point(
        y_true, y_proba, mel_idx=mel_idx, sweep=sweep,
        gate_thresholds={
            "accuracy": 0.80,
            "balanced_accuracy": 0.65,
            "macro_f1": 0.65,
            "mel_recall": float(min_recall),
        },
    )
    selected = dict(res["selected"])
    selected["applied"] = bool(res["gate_passed"])
    return selected


def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, ci=0.95, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    indices = rng.integers(0, len(y_true), size=(n_boot, len(y_true)))
    values = np.asarray([metric_fn(y_true[i], y_pred[i]) for i in indices])
    alpha = (1.0 - ci) / 2.0
    return {
        "value": float(metric_fn(y_true, y_pred)),
        "ci_lower": float(np.percentile(values, 100 * alpha)),
        "ci_upper": float(np.percentile(values, 100 * (1 - alpha))),
    }


def compute_metrics_from_arrays(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    label_map: dict,
    mel_class_index: int | None = 4,
    y_pred: np.ndarray | None = None,
    bootstrap_samples: int = 1000,
    seed: int = 42,
) -> tuple[dict, str, np.ndarray, np.ndarray]:
    """Calcula todas las métricas requeridas por B10 a partir de arrays (y_true, probabilities)."""
    y_true = np.asarray(y_true, dtype=int)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if y_pred is None:
        y_pred = np.argmax(probabilities, axis=1)
    else:
        y_pred = np.asarray(y_pred, dtype=int)

    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in sorted(idx_to_label.keys())]
    class_indices = list(range(len(target_names)))

    report_text = classification_report(
        y_true, y_pred, labels=class_indices,
        target_names=target_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, labels=class_indices,
        target_names=target_names, zero_division=0, output_dict=True
    )

    cm = confusion_matrix(y_true, y_pred, labels=class_indices)
    normalized_cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    specificity = _specificity_by_class(cm)

    try:
        y_onehot = tf.keras.utils.to_categorical(y_true, num_classes=len(target_names))
        auc_by_class = roc_auc_score(y_onehot, probabilities, average=None, multi_class='ovr')
        macro_auc = float(np.mean(auc_by_class))
    except ValueError:
        auc_by_class = np.full(len(target_names), np.nan)
        macro_auc = float("nan")

    summary = {
        'accuracy': float(accuracy_score(y_true, y_pred)),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_auc_ovr': macro_auc,
        'macro_avg': {
            'precision': float(report_dict['macro avg']['precision']),
            'recall': float(report_dict['macro avg']['recall']),
            'f1_score': float(report_dict['macro avg']['f1-score']),
        },
        'weighted_avg': {
            'precision': float(report_dict['weighted avg']['precision']),
            'recall': float(report_dict['weighted avg']['recall']),
            'f1_score': float(report_dict['weighted avg']['f1-score']),
        },
        'per_class': {},
    }

    for index, name in enumerate(target_names):
        summary['per_class'][name] = {
            'precision': float(report_dict[name]['precision']),
            'recall': float(report_dict[name]['recall']),
            'f1_score': float(report_dict[name]['f1-score']),
            'specificity': float(specificity[index]),
            'auc_ovr': float(auc_by_class[index]),
            'support': int(report_dict[name]['support']),
        }

    if mel_class_index is not None and 'mel' in report_dict:
        summary['recall_melanoma'] = float(report_dict['mel']['recall'])
        summary['mel_recall'] = summary['recall_melanoma']
        summary['mel_sensitivity'] = summary['recall_melanoma']
        summary['mel_specificity'] = float(specificity[mel_class_index])
        binary_true = (y_true == mel_class_index).astype(int)
        binary_score = probabilities[:, mel_class_index]
        try:
            summary['mel_auc'] = float(roc_auc_score(binary_true, binary_score))
        except ValueError:
            summary['mel_auc'] = float("nan")

    summary['bootstrap_ci_95'] = _bootstrap_ci(
        y_true, y_pred, mel_class_index, bootstrap_samples, seed
    )
    return summary, report_text, cm, normalized_cm


# Alias sin espacio para importación directa
compute_metrics_from_arrays = compute_metrics_from_arrays if 'compute_metrics_from_arrays' in locals() else None


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    label_map: dict,
    output_dir: str | Path,
    mel_class_index: int = None,
    tta: bool = False,
    bootstrap_samples: int = 1000,
    seed: int = 42,
    val_ds=None,
    mel_threshold_enabled: bool = False,
    mel_threshold_min_recall: float = 0.65,
    mel_threshold_value: float = None,
    loaded_model_path: str | Path = None,
    prior_alpha: float = 0.0,
    class_weights_vector: np.ndarray | None = None,
    split_prefix: str = "test",
) -> dict:
    """
    Evalúa el modelo (con argmax puro por defecto) y guarda:
    - `<split_prefix>_probs.npy`, `<split_prefix>_labels.npy` (y `val_probs.npy`/`val_labels.npy` si se pasa `val_ds`)
    - `summary.json` y `evaluation_summary.json` con `checkpoint_path`, `mel_threshold`, `tta`, `prior_alpha`
    - `classification_report.txt`, `confusion_matrix.{png,csv}`, `confusion_matrix_normalized.csv`
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    y_true, raw_probabilities = _collect_predictions(model, test_ds, tta)
    np.save(output_dir / f"{split_prefix}_probs.npy", raw_probabilities)
    np.save(output_dir / f"{split_prefix}_labels.npy", y_true)

    val_true, val_raw_probabilities = None, None
    if val_ds is not None:
        val_true, val_raw_probabilities = _collect_predictions(model, val_ds, tta)
        np.save(output_dir / "val_probs.npy", val_raw_probabilities)
        np.save(output_dir / "val_labels.npy", val_true)

    probabilities = apply_prior_correction(raw_probabilities, class_weights_vector, prior_alpha)
    val_probabilities = (
        apply_prior_correction(val_raw_probabilities, class_weights_vector, prior_alpha)
        if val_raw_probabilities is not None else None
    )

    y_pred = np.argmax(probabilities, axis=1)
    threshold_result = None
    if mel_threshold_enabled and mel_class_index is not None:
        if mel_threshold_value is None:
            if val_probabilities is None:
                raise ValueError("val_ds is required to optimize the MEL threshold")
            threshold_result = optimize_mel_threshold(
                val_true, val_probabilities, mel_class_index, mel_threshold_min_recall
            )
            argmax_predictions = np.argmax(val_probabilities, axis=1)
            threshold_result["mel_recall_at_argmax"] = float(
                recall_score(
                    val_true == mel_class_index,
                    argmax_predictions == mel_class_index,
                    zero_division=0,
                )
            )
            threshold_result["macro_f1_at_argmax"] = float(
                f1_score(val_true, argmax_predictions, average="macro", zero_division=0)
            )
        else:
            threshold_result = {"threshold": float(mel_threshold_value), "applied": True}
        y_pred = apply_mel_threshold(
            probabilities, threshold_result["threshold"], mel_class_index
        )

    summary, report_text, cm, normalized_cm = compute_metrics_from_arrays(
        y_true=y_true,
        probabilities=probabilities,
        label_map=label_map,
        mel_class_index=mel_class_index,
        y_pred=y_pred,
        bootstrap_samples=bootstrap_samples,
        seed=seed,
    )

    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in sorted(idx_to_label.keys())]

    with open(output_dir / 'classification_report.txt', 'w', encoding='utf-8') as f:
        f.write(report_text)

    _save_confusion_matrix(cm, target_names, output_dir / 'confusion_matrix.png')
    np.savetxt(output_dir / 'confusion_matrix.csv', cm, fmt='%d', delimiter=',')
    np.savetxt(output_dir / 'confusion_matrix_normalized.csv', normalized_cm, delimiter=',')

    ckpt_str = str(loaded_model_path) if loaded_model_path is not None else getattr(model, '_loaded_model_path', None)
    summary['checkpoint_path'] = ckpt_str
    summary['loaded_model_path'] = ckpt_str
    summary['mel_threshold'] = threshold_result
    summary['tta'] = bool(tta)
    summary['prior_alpha'] = float(prior_alpha)

    with open(output_dir / 'evaluation_summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)
    with open(output_dir / 'summary.json', 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    return summary


def _predict(model, images, tta):
    if not tta:
        return model.predict(images, verbose=0)
    if isinstance(images, (tuple, list)):
        image, clinical = images
        views = (
            image,
            tf.image.flip_left_right(image),
            tf.image.flip_up_down(image),
            tf.image.flip_left_right(tf.image.flip_up_down(image)),
        )
        return np.mean([
            model.predict((view, clinical), verbose=0) for view in views
        ], axis=0)
    views = (
        images,
        tf.image.flip_left_right(images),
        tf.image.flip_up_down(images),
        tf.image.flip_left_right(tf.image.flip_up_down(images)),
    )
    return np.mean([model.predict(view, verbose=0) for view in views], axis=0)


def _collect_predictions(model, dataset, tta):
    labels = []
    probabilities = []
    for batch in dataset:
        inputs, target = batch[:2]
        probabilities.append(_predict(model, inputs, tta))
        t_np = target.numpy()
        if t_np.ndim == 2 and t_np.shape[-1] > 1:
            t_np = np.argmax(t_np, axis=-1)
        labels.extend(t_np)
    return np.asarray(labels, dtype=np.int32), np.concatenate(probabilities, axis=0)


def _specificity_by_class(cm):
    total = cm.sum()
    return np.asarray([
        (total - cm[index].sum() - cm[:, index].sum() + cm[index, index]) /
        max(total - cm[index].sum(), 1)
        for index in range(len(cm))
    ])


def _bootstrap_ci(y_true, y_pred, mel_index, samples, seed):
    if samples <= 0:
        return {}
    rng = np.random.default_rng(seed)
    values = {'accuracy': [], 'macro_f1': [], 'balanced_accuracy': [], 'mel_sensitivity': []}
    for _ in range(samples):
        indices = rng.integers(0, len(y_true), len(y_true))
        yt, yp = y_true[indices], y_pred[indices]
        values['accuracy'].append(accuracy_score(yt, yp))
        values['macro_f1'].append(f1_score(yt, yp, average='macro', zero_division=0))
        values['balanced_accuracy'].append(balanced_accuracy_score(yt, yp))
        if mel_index is not None:
            values['mel_sensitivity'].append(
                recall_score(yt == mel_index, yp == mel_index, zero_division=0)
            )
    return {
        key: [float(np.percentile(value, 2.5)), float(np.percentile(value, 97.5))]
        for key, value in values.items()
    }


def _save_confusion_matrix(cm: np.ndarray, labels: list, output_path: Path):
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=labels, yticklabels=labels,
        ax=ax, square=True, linewidths=0.5
    )
    ax.set_xlabel('Predicción', fontsize=12)
    ax.set_ylabel('Verdadero', fontsize=12)
    ax.set_title('Matriz de Confusión', fontsize=14)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
