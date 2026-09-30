"""
Comparador de resultados entre las tres arquitecturas.

Consolida los reportes de evaluación de cada corrida (experiments/<run_id>/)
en una tabla comparativa única, cubriendo el objetivo específico 3 de la tesis:
comparar ResNet50, DenseNet121 y MobileNetV3Large.
"""

import json
from pathlib import Path

import pandas as pd


def compare_experiments(experiments_dir: str | Path, output_path: str | Path = None) -> pd.DataFrame:
    """
    Lee los evaluation_summary.json de cada corrida y genera
    una tabla comparativa.

    Args:
        experiments_dir: Directorio raíz de experimentos (ej. 'experiments/').
        output_path: Ruta para guardar el CSV comparativo (opcional).

    Returns:
        DataFrame con una fila por corrida y columnas de métricas.
    """
    experiments_dir = Path(experiments_dir)
    rows = []

    for run_dir in sorted(experiments_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        summary_path = run_dir / 'evaluation_summary.json'
        if not summary_path.exists():
            continue

        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)

        # Extraer arquitectura del run_id (ej. densenet121_20260916_164200)
        run_id = run_dir.name
        architecture = run_id.rsplit('_', 2)[0] if run_id.count('_') >= 2 else run_id

        row = {
            'run_id': run_id,
            'architecture': architecture,
            'accuracy': summary.get('accuracy', None),
            'recall_melanoma': summary.get('recall_melanoma', None),
            'f1_macro': summary.get('macro_avg', {}).get('f1_score', None),
            'precision_macro': summary.get('macro_avg', {}).get('precision', None),
            'recall_macro': summary.get('macro_avg', {}).get('recall', None),
            'f1_weighted': summary.get('weighted_avg', {}).get('f1_score', None),
        }

        # Intentar leer info de entrenamiento del CSV log
        csv_log = run_dir / 'training_log.csv'
        if csv_log.exists():
            try:
                log_df = pd.read_csv(csv_log)
                row['total_epochs'] = len(log_df)
                row['best_val_accuracy'] = log_df['val_accuracy'].max() if 'val_accuracy' in log_df.columns else None
            except Exception:
                pass

        rows.append(row)

    if not rows:
        print(f"No se encontraron resultados en {experiments_dir}")
        return pd.DataFrame()

    comparison = pd.DataFrame(rows)

    # Ordenar por recall_melanoma descendente (prioridad clínica)
    if 'recall_melanoma' in comparison.columns:
        comparison = comparison.sort_values('recall_melanoma', ascending=False)

    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        comparison.to_csv(output_path, index=False)
        print(f"Comparación guardada en: {output_path}")

        # También generar versión Markdown
        md_path = output_path.with_suffix('.md')
        with open(md_path, 'w', encoding='utf-8') as f:
            f.write("# Comparación de Arquitecturas\n\n")
            f.write(comparison.to_markdown(index=False))
            f.write("\n")
        print(f"Versión Markdown guardada en: {md_path}")

    return comparison
