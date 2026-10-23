"""
Evaluación post-entrenamiento sobre el set de test.

Genera:
- classification_report (accuracy, precision, recall, F1 por clase)
- confusion_matrix como heatmap PNG
- Resumen JSON con todas las métricas

El recall de melanoma se resalta como métrica principal
(prioridad clínica: minimizar falsos negativos).
"""

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')  # Backend no interactivo para servidores/CI
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    balanced_accuracy_score, f1_score, precision_score, recall_score,
    roc_auc_score,
)


def apply_mel_threshold(y_proba, threshold, mel_idx=4):
    probabilities = np.asarray(y_proba)
    predictions = probabilities.argmax(axis=1)
    predictions[probabilities[:, mel_idx] > threshold] = mel_idx
    return predictions


def optimize_mel_threshold(y_true, y_proba, mel_idx=4, min_recall=0.80,
                           sweep=None):
    if sweep is None:
        sweep = np.arange(0.05, 0.55, 0.01)
    y_true = np.asarray(y_true)
    probabilities = np.asarray(y_proba)
    best = None
    fallback = None
    for threshold in sweep:
        predictions = apply_mel_threshold(probabilities, threshold, mel_idx)
        recall = recall_score(
            y_true == mel_idx, predictions == mel_idx, zero_division=0
        )
        precision = precision_score(
            y_true == mel_idx, predictions == mel_idx, zero_division=0
        )
        macro_f1 = f1_score(y_true, predictions, average="macro", zero_division=0)
        candidate = {
            "threshold": float(threshold),
            "macro_f1": float(macro_f1),
            "mel_recall": float(recall),
            "mel_precision": float(precision),
        }
        if fallback is None or (recall, macro_f1) > (
            fallback["mel_recall"], fallback["macro_f1"]
        ):
            fallback = candidate
        if recall >= min_recall and (
            best is None or macro_f1 > best["macro_f1"]
        ):
            best = candidate
    chosen = best or fallback
    if chosen is None:
        raise ValueError("Threshold sweep produced no candidates.")
    chosen["applied"] = best is not None
    return chosen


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
    mel_threshold_min_recall: float = 0.80,
    mel_threshold_value: float = None,
    loaded_model_path: str | Path = None,
    prior_alpha: float = 0.0,
) -> dict:
    """
    Evalúa el modelo sobre el set de test y genera reportes.

    Args:
        model: Modelo entrenado.
        test_ds: tf.data.Dataset de test.
        label_map: Diccionario {label_string: int_index}.
        output_dir: Directorio donde guardar los reportes.
        mel_class_index: Índice de la clase 'mel'.

    Returns:
        Diccionario con métricas resumen.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ── Predicciones ───────────────────────────────────────────────────
    y_true, probabilities = _collect_predictions(model, test_ds, tta)
    np.save(output_dir / "test_probs.npy", probabilities)
    np.save(output_dir / "test_labels.npy", y_true)
    if val_ds is not None:
        val_true, val_probabilities = _collect_predictions(model, val_ds, tta)
        np.save(output_dir / "val_probs.npy", val_probabilities)
        np.save(output_dir / "val_labels.npy", val_true)
    y_pred = np.argmax(probabilities, axis=1)
    threshold_result = None
    if mel_threshold_enabled and mel_class_index is not None:
        if mel_threshold_value is None:
            if val_ds is None:
                raise ValueError(
                    "val_ds is required to optimize the MEL threshold"
                )
            threshold_result = optimize_mel_threshold(
                val_true, val_probabilities, mel_class_index,
                mel_threshold_min_recall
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
                f1_score(
                    val_true, argmax_predictions, average="macro", zero_division=0
                )
            )
        else:
            threshold_result = {"threshold": float(mel_threshold_value)}
        y_pred = apply_mel_threshold(
            probabilities, threshold_result["threshold"], mel_class_index
        )

    # Mapeo inverso: index → label_string
    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in sorted(idx_to_label.keys())]
    class_indices = list(range(len(target_names)))

    # ── Classification Report ──────────────────────────────────────────
    report_text = classification_report(
        y_true, y_pred, labels=class_indices,
        target_names=target_names, digits=4, zero_division=0
    )

    report_dict = classification_report(
        y_true, y_pred,
        labels=class_indices, target_names=target_names,
        zero_division=0,
        output_dict=True
    )

    # Guardar como texto
    report_path = output_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    # ── Confusion Matrix ───────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred, labels=class_indices)
    _save_confusion_matrix(cm, target_names, output_dir / 'confusion_matrix.png')
    np.savetxt(output_dir / 'confusion_matrix.csv', cm, fmt='%d', delimiter=',')
    normalized_cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    np.savetxt(output_dir / 'confusion_matrix_normalized.csv', normalized_cm, delimiter=',')

    specificity = _specificity_by_class(cm)
    try:
        auc_by_class = roc_auc_score(
            tf.keras.utils.to_categorical(y_true, num_classes=len(target_names)),
            probabilities, average=None
        )
        macro_auc = float(np.mean(auc_by_class))
    except ValueError:
        auc_by_class = np.full(len(target_names), np.nan)
        macro_auc = float("nan")

    # ── Resumen JSON ───────────────────────────────────────────────────
    summary = {
        'accuracy': float(report_dict['accuracy']),
        'balanced_accuracy': float(balanced_accuracy_score(y_true, y_pred)),
        'macro_f1': float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'weighted_f1': float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'macro_precision': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_recall': float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
        'macro_auc_ovr': macro_auc,
        'macro_avg': {
            'precision': float(report_dict['macro avg']['precision']),
            'recall': float(report_dict['macro avg']['recall']),
            'f1_score': float(report_dict['macro avg']['f1-score'])
        },
        'weighted_avg': {
            'precision': float(report_dict['weighted avg']['precision']),
            'recall': float(report_dict['weighted avg']['recall']),
            'f1_score': float(report_dict['weighted avg']['f1-score'])
        },
        'per_class': {}
    }
    if loaded_model_path is not None:
        summary['checkpoint_path'] = str(loaded_model_path)
        summary['loaded_model_path'] = str(loaded_model_path)
    summary['tta'] = bool(tta)
    summary['prior_alpha'] = float(prior_alpha)

    for index, name in enumerate(target_names):
        summary['per_class'][name] = {
            'precision': float(report_dict[name]['precision']),
            'recall': float(report_dict[name]['recall']),
            'f1_score': float(report_dict[name]['f1-score']),
            'specificity': float(specificity[index]),
            'auc_ovr': float(auc_by_class[index]),
            'support': int(report_dict[name]['support'])
        }

    # Recall de melanoma resaltado
    if mel_class_index is not None and 'mel' in report_dict:
        summary['recall_melanoma'] = float(report_dict['mel']['recall'])
        summary['mel_sensitivity'] = summary['recall_melanoma']
        summary['mel_specificity'] = float(specificity[mel_class_index])
        binary_true = (y_true == mel_class_index).astype(int)
        binary_score = probabilities[:, mel_class_index]
        summary['mel_auc'] = float(roc_auc_score(binary_true, binary_score))
    summary['bootstrap_ci_95'] = _bootstrap_ci(
        y_true, y_pred, mel_class_index, bootstrap_samples, seed
    )
    if threshold_result is not None:
        summary["mel_threshold"] = threshold_result

    summary_path = output_dir / 'evaluation_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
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
            image, tf.image.flip_left_right(image),
            tf.image.flip_up_down(image),
            tf.image.flip_left_right(tf.image.flip_up_down(image)),
        )
        return np.mean([
            model.predict((view, clinical), verbose=0) for view in views
        ], axis=0)
    views = (images, tf.image.flip_left_right(images),
             tf.image.flip_up_down(images),
             tf.image.flip_left_right(tf.image.flip_up_down(images)))
    return np.mean([model.predict(view, verbose=0) for view in views], axis=0)


def _collect_predictions(model, dataset, tta):
    labels = []
    probabilities = []
    for batch in dataset:
        inputs, target = batch[:2]
        probabilities.append(_predict(model, inputs, tta))
        labels.extend(target.numpy())
    return np.asarray(labels), np.concatenate(probabilities, axis=0)


def _specificity_by_class(cm):
    total = cm.sum()
    return np.asarray([
        (total - cm[index].sum() - cm[:, index].sum() + cm[index, index]) /
        max(total - cm[:, index].sum(), 1)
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
    """
    Genera y guarda un heatmap de la matriz de confusión.
    """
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
