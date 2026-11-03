"""
CLI principal para entrenamiento de modelos CNN / BiLSTM sobre HAM10000.

Por defecto la evaluación posterior utiliza `argmax` puro. El umbral MEL, TTA y
la corrección de priors solo se activan mediante flags explícitos.
"""

import argparse
import logging
import sys
import os
import inspect
import copy
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def setup_logger(log_file: str = None) -> logging.Logger:
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def _load_config(config_path: str) -> dict:
    import yaml

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config no encontrado: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _build_registry():
    from src.models.model_registry import ModelRegistry
    from src.models import (
        resnet50_builder, densenet121_builder, mobilenetv3_builder,
        cnn_bilstm_builder, densenet121_bilstm_builder,
        efficientnetv2s_builder, convnext_tiny_builder,
    )

    registry = ModelRegistry()
    registry.register('resnet50', resnet50_builder)
    registry.register('densenet121', densenet121_builder)
    registry.register('mobilenetv3', mobilenetv3_builder)
    registry.register('cnn_bilstm', cnn_bilstm_builder)
    registry.register('densenet121_bilstm', densenet121_bilstm_builder)
    registry.register('efficientnetv2s', efficientnetv2s_builder)
    registry.register('convnext_tiny', convnext_tiny_builder)

    return registry


def _find_resume_model(resume_dir: Path) -> tuple:
    run_id = resume_dir.name
    direct_model = resume_dir / 'best_model.keras'
    if direct_model.exists():
        return direct_model, 'phase2'

    phase2_dir = resume_dir.parent / f"{run_id}_phase2"
    phase1_dir = resume_dir.parent / f"{run_id}_phase1"

    if phase2_dir.exists() and (phase2_dir / 'best_model.keras').exists():
        return phase2_dir / 'best_model.keras', 'done'

    if phase1_dir.exists() and (phase1_dir / 'best_model.keras').exists():
        return phase1_dir / 'best_model.keras', 'phase2'

    for p in sorted(resume_dir.rglob('best_model.keras')):
        if '_phase2' in str(p.parent):
            return p, 'done'
        elif '_phase1' in str(p.parent):
            return p, 'phase2'
        return p, 'phase2'

    return None, None


def run_training(args, config: dict, logger: logging.Logger):
    import numpy as np
    import tensorflow as tf
    from src.data.dataset_loader import DatasetLoader
    from src.data.class_weights import compute_weights
    from src.training.trainer import Trainer, SparseClassRecall
    from src.training.callbacks import generate_run_id, build_callbacks, save_run_config
    from src.utils.gpu import setup_gpu
    from src.utils.seeds import fix_seeds

    seed = int(config.get('seed', 42))
    fix_seeds(seed)
    hw_info = setup_gpu(config)

    architecture = args.architecture or config.get('architecture', 'densenet121')
    config['architecture'] = architecture
    registry = _build_registry()
    builder = registry.get(architecture)
    logger.info(f"Arquitectura seleccionada: {architecture}")

    if args.batch_size:
        config['batch_size'] = args.batch_size
    if args.epochs:
        config['max_epochs'] = args.epochs

    preprocess_fn = builder.get_preprocess_fn()
    loader = DatasetLoader(config, preprocess_fn)
    train_ds, val_ds, test_ds = loader.build()

    n_classes = loader.get_n_classes()
    mel_index = loader.mel_class_index
    logger.info(f"Clases descubiertas: {n_classes} — {loader.label_map}")

    class_weight_dict = None
    if config.get('class_weights', True):
        y_train = loader.get_train_labels()
        weight_config = config.get('class_weights', {})
        mode = weight_config.get('mode', 'sqrt_balanced') if isinstance(weight_config, dict) else 'sqrt_balanced'
        class_weight_dict = compute_weights(y_train, mode)
        logger.info(f"Class weights ({mode}): {class_weight_dict}")

    experiments_dir = config.get('experiments_dir', 'experiments')
    resume_phase = None

    if args.resume:
        resume_dir = Path(args.resume)
        model_path, resume_phase = _find_resume_model(resume_dir)
        if model_path is None:
            logger.error(f"No se encontró un modelo para reanudar en {resume_dir}")
            sys.exit(1)

        if resume_phase == 'done':
            logger.info("Ambas fases ya completadas. Pasando a evaluación.")
            best_model = tf.keras.models.load_model(
                model_path,
                custom_objects={'SparseClassRecall': SparseClassRecall},
            )
            best_model._loaded_model_path = str(model_path)
            _evaluate_and_finish(
                best_model, val_ds, test_ds, loader, mel_index,
                experiments_dir, resume_dir.name, logger, args
            )
            return

        logger.info(f"Reanudando desde: {model_path} (fase: {resume_phase})")
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={'SparseClassRecall': SparseClassRecall},
        )
        base_model = builder.get_base_model(model)
        run_id = resume_dir.name
    else:
        input_shape = loader.input_shape
        config['input_shape'] = list(input_shape)
        n_clinical = int(config.get('clinical_features', {}).get('n_clinical', 0))
        if config.get('clinical_features', {}).get('enabled', False):
            n_clinical = 12
        build_kwargs = {'n_clinical': n_clinical} if 'n_clinical' in inspect.signature(builder.build).parameters else {}
        model = builder.build(input_shape, n_classes, **build_kwargs)
        base_model = builder.get_base_model(model)
        run_id = args.run_id or generate_run_id(architecture)

    total_params = model.count_params()
    logger.info(f"Modelo: {total_params:,} parámetros totales")

    split_csv = config.get('split', {}).get('csv')
    metadata = {
        'protocol': config.get('split', {}).get('protocol'),
        'split_hash': None,
        'recipe': config.get('recipe_name', Path(args.config).stem),
        'seed': seed,
        'total_params': int(model.count_params()),
        'trainable_params': int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights)),
    }
    if split_csv:
        from src.utils.hashing import compute_file_hash
        metadata['split_hash'] = compute_file_hash(Path(split_csv))

    save_run_config(
        config, run_id, experiments_dir,
        label_map=loader.label_map, hw_info=hw_info, metadata=metadata
    )

    callbacks_conf = config.get('callbacks', {})
    y_val = np.concatenate([batch[1].numpy() for batch in val_ds])

    if resume_phase == 'phase2':
        callbacks_p2_conf = _prepare_phase2_callbacks_conf(callbacks_conf, config)
        callbacks_p2 = build_callbacks(
            callbacks_p2_conf, run_id + '_phase2', experiments_dir,
            val_ds=val_ds, y_val=y_val, mel_idx=mel_index
        )
        trainer = Trainer(model, base_model, config, builder)
        histories = trainer.train_phase2_only(
            train_ds, val_ds,
            callbacks_phase2=callbacks_p2,
            class_weight_dict=class_weight_dict,
            mel_class_index=mel_index
        )
    else:
        callbacks_p1_conf = _prepare_phase1_callbacks_conf(callbacks_conf, config, is_scratch=(base_model is None))
        callbacks_p1 = build_callbacks(
            callbacks_p1_conf, run_id + '_phase1', experiments_dir,
            val_ds=val_ds, y_val=y_val, mel_idx=mel_index
        )
        callbacks_p2_conf = _prepare_phase2_callbacks_conf(callbacks_conf, config)
        callbacks_p2 = build_callbacks(
            callbacks_p2_conf, run_id + '_phase2', experiments_dir,
            val_ds=val_ds, y_val=y_val, mel_idx=mel_index
        )

        trainer = Trainer(model, base_model, config, builder)
        histories = trainer.train(
            train_ds, val_ds,
            callbacks_phase1=callbacks_p1,
            callbacks_phase2=callbacks_p2,
            class_weight_dict=class_weight_dict,
            mel_class_index=mel_index
        )

    best_phase = 'phase2' if histories.get('phase2') else 'phase1'
    best_model_path = Path(experiments_dir) / f"{run_id}_{best_phase}" / 'best_model.keras'

    # Actualizar run_config.json con checkpoint_path y parámetros entrenables finales
    run_config_path = Path(experiments_dir) / run_id / 'run_config.json'
    if run_config_path.exists():
        with run_config_path.open('r', encoding='utf-8') as handle:
            rc = json.load(handle)
        rc['checkpoint_path'] = str(best_model_path.resolve()) if best_model_path.exists() else None
        rc['trainable_params'] = int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))
        with run_config_path.open('w', encoding='utf-8') as handle:
            json.dump(rc, handle, indent=4, ensure_ascii=False)

    if args.skip_test:
        logger.info("Evaluación de test omitida (--skip-test); se conservaron los checkpoints.")
        return

    logger.info("=" * 60)
    logger.info("EVALUACIÓN SOBRE SET DE TEST")
    logger.info("=" * 60)

    if best_model_path.exists():
        logger.info(f"Cargando mejor modelo: {best_model_path}")
        best_model = tf.keras.models.load_model(
            best_model_path,
            custom_objects={'SparseClassRecall': SparseClassRecall},
        )
        best_model._loaded_model_path = str(best_model_path.resolve())
    else:
        logger.warning("No se encontró checkpoint. Evaluando modelo actual.")
        best_model = model

    _evaluate_and_finish(
        best_model, val_ds, test_ds, loader, mel_index,
        experiments_dir, run_id, logger, args
    )


def _prepare_phase1_callbacks_conf(callbacks_conf: dict, config: dict, is_scratch: bool = False) -> dict:
    conf = copy.deepcopy(callbacks_conf)
    if is_scratch:
        scratch_conf = config.get('scratch', {})
        conf['lr_schedule'] = scratch_conf.get('lr_schedule', 'cosine_warmup')
        conf['learning_rate'] = scratch_conf.get('learning_rate', 1e-3)
        conf.update({
            'lr_start': scratch_conf.get('lr_start', 1e-5),
            'lr_peak': scratch_conf.get('lr_peak', scratch_conf.get('learning_rate', 1e-3)),
            'lr_end': scratch_conf.get('lr_end', 1e-5),
            'warmup_epochs': scratch_conf.get('warmup_epochs', 3),
            'epochs': scratch_conf.get('epochs', 100),
        })
        es = conf.setdefault('early_stopping', {})
        es['patience'] = scratch_conf.get('patience', 20)
        es['min_epochs'] = scratch_conf.get('min_epochs', scratch_conf.get('start_from_epoch', 30))
    else:
        p1_conf = config.get('phase1', {})
        es = conf.setdefault('early_stopping', {})
        es['patience'] = p1_conf.get('patience', 5)
        es['min_epochs'] = p1_conf.get('min_epochs', p1_conf.get('start_from_epoch', 0))
    return conf


def _prepare_phase2_callbacks_conf(callbacks_conf: dict, config: dict) -> dict:
    conf = copy.deepcopy(callbacks_conf)
    phase2_conf = config.get('phase2', {})
    conf['lr_schedule'] = phase2_conf.get('lr_schedule', 'cosine_warmup')
    conf['learning_rate'] = phase2_conf.get('learning_rate', 5e-5)
    conf.update({
        'lr_start': phase2_conf.get('lr_start', 1e-5),
        'lr_peak': phase2_conf.get('lr_peak', phase2_conf.get('learning_rate', 5e-5)),
        'lr_end': phase2_conf.get('lr_end', 1e-6),
        'warmup_epochs': phase2_conf.get('warmup_epochs', 2),
        'epochs': phase2_conf.get('epochs', 40),
    })
    es = conf.setdefault('early_stopping', {})
    es['patience'] = phase2_conf.get('patience', 15)
    es['min_epochs'] = phase2_conf.get('min_epochs', phase2_conf.get('start_from_epoch', 20))
    rlr = conf.setdefault('reduce_lr', {})
    rlr['patience'] = phase2_conf.get('rlr_patience', 4)
    rlr['factor'] = phase2_conf.get('rlr_factor', 0.3)
    return conf


def _evaluate_and_finish(model, val_ds, test_ds, loader, mel_index,
                         experiments_dir, run_id, logger, args):
    from src.evaluation.metrics import evaluate_model

    eval_dir = Path(experiments_dir) / run_id
    eval_dir.mkdir(parents=True, exist_ok=True)

    summary = evaluate_model(
        model, test_ds, val_ds=val_ds,
        label_map=loader.label_map,
        output_dir=eval_dir,
        mel_class_index=mel_index,
        mel_threshold_enabled=bool(getattr(args, 'mel_threshold', False)),
        loaded_model_path=getattr(model, '_loaded_model_path', None),
        tta=bool(getattr(args, 'tta', False)),
        prior_alpha=float(getattr(args, 'prior_alpha', 0.0)),
    )

    run_config_path = eval_dir / 'run_config.json'
    if run_config_path.exists():
        with run_config_path.open('r', encoding='utf-8') as handle:
            run_config = json.load(handle)
        run_config['mel_threshold'] = summary.get('mel_threshold')
        run_config['checkpoint_path'] = summary.get('checkpoint_path')
        run_config['tta'] = summary.get('tta', False)
        run_config['prior_alpha'] = summary.get('prior_alpha', 0.0)
        with run_config_path.open('w', encoding='utf-8') as handle:
            json.dump(run_config, handle, indent=2)

    logger.info(f"Accuracy: {summary['accuracy']:.4f}")
    if 'recall_melanoma' in summary:
        logger.info(f"Recall Melanoma: {summary['recall_melanoma']:.4f}")
    logger.info(f"F1 Macro: {summary['macro_avg']['f1_score']:.4f}")
    logger.info(f"Reportes guardados en: {eval_dir}")
    logger.info("Entrenamiento finalizado.")


def run_compare(logger: logging.Logger, experiments_dir: str = 'experiments'):
    from src.evaluation.comparator import compare_experiments

    logger.info("Comparando resultados de todas las corridas...")
    comparison = compare_experiments(
        experiments_dir,
        output_path=f'{experiments_dir}/comparison.csv'
    )
    if not comparison.empty:
        logger.info("\n" + comparison.to_string(index=False))
    else:
        logger.warning("No hay resultados para comparar.")


def main():
    parser = argparse.ArgumentParser(
        description='Entrenamiento de modelos CNN/BiLSTM para clasificación de melanoma (HAM10000)'
    )
    parser.add_argument(
        '--architecture', type=str, default=None,
        help='Arquitectura: cnn_bilstm, densenet121_bilstm, densenet121, resnet50, mobilenetv3'
    )
    parser.add_argument(
        '--config', type=str, default='config/training_config.yaml',
        help='Ruta al archivo de configuración'
    )
    parser.add_argument('--run-id', type=str, default=None, help='ID explícito de la corrida')
    parser.add_argument('--batch-size', type=int, default=None, help='Override del batch size')
    parser.add_argument('--epochs', type=int, default=None, help='Override del número máximo de épocas')
    parser.add_argument(
        '--protocol', choices=('grouped', 'random'), default=None,
        help='Override del protocolo y CSV de split (grouped=B, random=A)'
    )
    parser.add_argument('--resume', type=str, default=None, help='Directorio de experimento a reanudar')
    parser.add_argument('--compare', action='store_true', help='Comparar resultados de las corridas')
    parser.add_argument('--evaluate-only', type=str, default=None, help='Ruta al .keras para solo evaluar')
    parser.add_argument('--skip-test', action='store_true', help='No evaluar test (obligatorio en desarrollo/Fase D)')
    parser.add_argument('--tta', action='store_true', help='Activar TTA de 4 flips durante evaluación')
    parser.add_argument('--mel-threshold', action='store_true', help='Activar umbral MEL durante evaluación')
    parser.add_argument('--prior-alpha', type=float, default=0.0, help='Exponente alpha para corrección de priors')

    args = parser.parse_args()
    logger = setup_logger(log_file='logs/training.log')

    if args.compare:
        config = _load_config(args.config)
        run_compare(logger, config.get('experiments_dir', 'experiments'))
        return

    try:
        config = _load_config(args.config)
        if args.protocol:
            split = config.setdefault('split', {})
            split['protocol'] = args.protocol
            seed = split.get('seed', config.get('seed', 42))
            split['csv'] = f"splits/ham10000_{args.protocol}_seed{seed}.csv"
        logger.info("Configuración cargada correctamente.")
    except Exception as e:
        logger.error(f"Error cargando configuración: {e}")
        sys.exit(1)

    if args.evaluate_only:
        import tensorflow as tf
        from src.data.dataset_loader import DatasetLoader
        from src.evaluation.metrics import evaluate_model
        from src.utils.seeds import fix_seeds
        from src.training.trainer import SparseClassRecall

        fix_seeds(config.get('seed', 42))
        architecture = args.architecture or config.get('architecture', 'densenet121')
        registry = _build_registry()
        builder = registry.get(architecture)

        preprocess_fn = builder.get_preprocess_fn()
        loader = DatasetLoader(config, preprocess_fn)
        _, val_ds, test_ds = loader.build()

        model_path = Path(args.evaluate_only)
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={'SparseClassRecall': SparseClassRecall},
        )
        eval_dir = model_path.parent

        evaluate_model(
            model, test_ds,
            label_map=loader.label_map,
            output_dir=eval_dir,
            mel_class_index=loader.mel_class_index,
            val_ds=val_ds,
            mel_threshold_enabled=args.mel_threshold,
            loaded_model_path=str(model_path.resolve()),
            tta=args.tta,
            prior_alpha=args.prior_alpha,
        )
        logger.info(f"Evaluación completada. Resultados en: {eval_dir}")
        return

    run_training(args, config, logger)


if __name__ == '__main__':
    main()
