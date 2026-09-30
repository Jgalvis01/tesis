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
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(
    model: tf.keras.Model,
    test_ds: tf.data.Dataset,
    label_map: dict,
    output_dir: str | Path,
    mel_class_index: int = None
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
    y_true = []
    y_pred = []

    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_pred.extend(np.argmax(predictions, axis=1))
        y_true.extend(labels.numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    # Mapeo inverso: index → label_string
    idx_to_label = {v: k for k, v in label_map.items()}
    target_names = [idx_to_label[i] for i in sorted(idx_to_label.keys())]

    # ── Classification Report ──────────────────────────────────────────
    report_text = classification_report(
        y_true, y_pred,
        target_names=target_names,
        digits=4
    )

    report_dict = classification_report(
        y_true, y_pred,
        target_names=target_names,
        output_dict=True
    )

    # Guardar como texto
    report_path = output_dir / 'classification_report.txt'
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(report_text)

    # ── Confusion Matrix ───────────────────────────────────────────────
    cm = confusion_matrix(y_true, y_pred)
    _save_confusion_matrix(cm, target_names, output_dir / 'confusion_matrix.png')

    # ── Resumen JSON ───────────────────────────────────────────────────
    summary = {
        'accuracy': float(report_dict['accuracy']),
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

    for name in target_names:
        summary['per_class'][name] = {
            'precision': float(report_dict[name]['precision']),
            'recall': float(report_dict[name]['recall']),
            'f1_score': float(report_dict[name]['f1-score']),
            'support': int(report_dict[name]['support'])
        }

    # Recall de melanoma resaltado
    if mel_class_index is not None and 'mel' in report_dict:
        summary['recall_melanoma'] = float(report_dict['mel']['recall'])

    summary_path = output_dir / 'evaluation_summary.json'
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=4, ensure_ascii=False)

    return summary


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
