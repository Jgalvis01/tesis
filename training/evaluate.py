"""
Evaluación independiente de un modelo entrenado.

Carga un modelo .keras y lo evalúa sobre el set de test,
generando classification_report, confusion_matrix y resumen JSON.

Uso:
    python evaluate.py path/to/best_model.keras --architecture densenet121
    python evaluate.py experiments/densenet121_*/best_model.keras
"""

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(
        description='Evaluar un modelo entrenado sobre el set de test'
    )
    parser.add_argument(
        'model_path', type=str,
        help='Ruta al archivo .keras del modelo a evaluar'
    )
    parser.add_argument(
        '--architecture', type=str, default='densenet121',
        help='Arquitectura del modelo (para preprocess_fn): resnet50, densenet121, mobilenetv3'
    )
    parser.add_argument(
        '--config', type=str, default='config/training_config.yaml',
        help='Ruta al archivo de configuración'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Directorio de salida para reportes (default: mismo dir que el modelo)'
    )
    parser.add_argument('--tta', action='store_true',
                        help='Promediar predicciones de cuatro vistas con flips')
    parser.add_argument('--mel-threshold', action='store_true',
                        help='Cargar y aplicar el umbral MEL guardado en run_config.json')
    parser.add_argument('--recompute-mel-threshold', action='store_true',
                        help='Recalcular MEL con validation; solo para debug')

    args = parser.parse_args()

    # Logger
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(ch)

    # Cargar config
    import yaml
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config no encontrado: {config_path}")
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # Seeds
    from src.utils.seeds import fix_seeds
    fix_seeds(config.get('seed', 42))

    # Builder
    from src.models.model_registry import ModelRegistry
    from src.models import (
        resnet50_builder, densenet121_builder, mobilenetv3_builder,
        cnn_bilstm_builder, densenet121_bilstm_builder,
    )

    registry = ModelRegistry()
    registry.register('resnet50', resnet50_builder)
    registry.register('densenet121', densenet121_builder)
    registry.register('mobilenetv3', mobilenetv3_builder)
    registry.register('cnn_bilstm', cnn_bilstm_builder)
    registry.register('densenet121_bilstm', densenet121_bilstm_builder)

    builder = registry.get(args.architecture)
    preprocess_fn = builder.get_preprocess_fn()

    # Dataset
    from src.data.dataset_loader import DatasetLoader
    loader = DatasetLoader(config, preprocess_fn)
    _, val_ds, test_ds = loader.build()

    # Modelo
    import tensorflow as tf
    from src.training.trainer import SparseClassRecall
    from src.training.loss_functions import SparseFocalLoss

    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error(f"Modelo no encontrado: {model_path}")
        sys.exit(1)

    logger.info(f"Cargando modelo: {model_path}")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            'SparseClassRecall': SparseClassRecall,
            'SparseFocalLoss': SparseFocalLoss,
        }
    )

    # Evaluar
    from src.evaluation.metrics import evaluate_model

    output_dir = Path(args.output_dir) if args.output_dir else model_path.parent
    run_config_path = model_path.parent.parent / 'run_config.json'
    mel_threshold_value = None
    if args.mel_threshold and not args.recompute_mel_threshold:
        if not run_config_path.exists():
            raise RuntimeError(
                f"No existe {run_config_path}; el modelo no tiene un threshold "
                "MEL persistido y no puede reportarse con --mel-threshold."
            )
        import json
        with run_config_path.open('r', encoding='utf-8') as handle:
            run_config = json.load(handle)
        threshold_data = run_config.get('mel_threshold')
        if not threshold_data or 'threshold' not in threshold_data:
            raise RuntimeError(
                "run_config.json no contiene mel_threshold. Ejecute train.py "
                "primero o use --recompute-mel-threshold solo para debug."
            )
        mel_threshold_value = float(threshold_data['threshold'])
    summary = evaluate_model(
        model, test_ds,
        label_map=loader.label_map,
        output_dir=output_dir,
        mel_class_index=loader.mel_class_index,
        tta=args.tta,
        val_ds=val_ds,
        mel_threshold_enabled=args.mel_threshold or args.recompute_mel_threshold,
        mel_threshold_value=mel_threshold_value,
    )

    logger.info(f"Accuracy: {summary['accuracy']:.4f}")
    if 'recall_melanoma' in summary:
        logger.info(f"Recall Melanoma: {summary['recall_melanoma']:.4f}")
    logger.info(f"F1 Macro: {summary['macro_avg']['f1_score']:.4f}")
    logger.info(f"Reportes guardados en: {output_dir}")


if __name__ == '__main__':
    main()
