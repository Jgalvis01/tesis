"""
Evaluación independiente de un modelo entrenado.

Por defecto evalúa con `argmax` puro. El umbral MEL, TTA y la corrección de priors
solo se activan con flags explícitos y quedan registrados en `summary.json`.
"""

import argparse
import logging
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(
        description='Evaluar un modelo entrenado sobre el set de test (o validación)'
    )
    parser.add_argument('model_path', type=str, help='Ruta al archivo .keras del modelo a evaluar')
    parser.add_argument(
        '--architecture', type=str, default='densenet121',
        help='Arquitectura del modelo: resnet50, densenet121, mobilenetv3, cnn_bilstm, densenet121_bilstm'
    )
    parser.add_argument('--config', type=str, default='config/training_config.yaml', help='Ruta al archivo YAML')
    parser.add_argument('--output-dir', type=str, default=None, help='Directorio de salida')
    parser.add_argument('--tta', action='store_true', help='Promediar predicciones de cuatro vistas con flips')
    parser.add_argument('--mel-threshold', action='store_true', help='Aplicar el umbral MEL guardado en run_config.json')
    parser.add_argument('--mel-threshold-value', type=float, default=None, help='Valor explícito de umbral MEL')
    parser.add_argument('--recompute-mel-threshold', action='store_true', help='Recalcular umbral MEL en validation')
    parser.add_argument('--prior-alpha', type=float, default=0.0, help='Exponente alpha para corrección de priors')

    args = parser.parse_args()

    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(ch)

    import yaml
    config_path = Path(args.config)
    if not config_path.exists():
        logger.error(f"Config no encontrado: {config_path}")
        sys.exit(1)

    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)

    from src.utils.seeds import fix_seeds
    fix_seeds(config.get('seed', 42))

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

    from src.data.dataset_loader import DatasetLoader
    from src.data.class_weights import weights_vector
    loader = DatasetLoader(config, preprocess_fn)
    _, val_ds, test_ds = loader.build()

    import tensorflow as tf
    from src.training.trainer import SparseClassRecall

    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error(f"Modelo no encontrado: {model_path}")
        sys.exit(1)

    logger.info(f"Cargando modelo: {model_path}")
    model = tf.keras.models.load_model(
        model_path,
        custom_objects={'SparseClassRecall': SparseClassRecall},
    )

    from src.evaluation.metrics import evaluate_model

    output_dir = Path(args.output_dir) if args.output_dir else model_path.parent
    run_config_path = model_path.parent.parent / 'run_config.json'
    mel_threshold_value = args.mel_threshold_value
    if args.mel_threshold and mel_threshold_value is None and not args.recompute_mel_threshold:
        if not run_config_path.exists():
            raise RuntimeError(f"No existe {run_config_path}; no se puede cargar mel_threshold.")
        with run_config_path.open('r', encoding='utf-8') as handle:
            run_config = json.load(handle)
        threshold_data = run_config.get('mel_threshold')
        if not threshold_data or 'threshold' not in threshold_data:
            raise RuntimeError("run_config.json no contiene mel_threshold.")
        mel_threshold_value = float(threshold_data['threshold'])

    w_vec = None
    if args.prior_alpha != 0.0:
        w_conf = config.get('class_weights', {})
        w_mode = w_conf.get('mode', 'sqrt_balanced') if isinstance(w_conf, dict) else 'sqrt_balanced'
        w_vec = weights_vector(loader.get_train_labels(), loader.get_n_classes(), w_mode)

    summary = evaluate_model(
        model, test_ds,
        label_map=loader.label_map,
        output_dir=output_dir,
        mel_class_index=loader.mel_class_index,
        tta=args.tta,
        val_ds=val_ds,
        mel_threshold_enabled=bool(args.mel_threshold or args.recompute_mel_threshold or mel_threshold_value is not None),
        mel_threshold_value=mel_threshold_value,
        loaded_model_path=str(model_path.resolve()),
        prior_alpha=args.prior_alpha,
        class_weights_vector=w_vec,
    )

    logger.info(f"Accuracy: {summary['accuracy']:.4f}")
    if 'recall_melanoma' in summary:
        logger.info(f"Recall Melanoma: {summary['recall_melanoma']:.4f}")
    logger.info(f"F1 Macro: {summary['macro_avg']['f1_score']:.4f}")
    logger.info(f"Reportes guardados en: {output_dir}")


if __name__ == '__main__':
    main()
