"""
CLI principal para entrenamiento de modelos CNN.

Punto de entrada unificado para entrenar, reanudar, evaluar y comparar
modelos de clasificación de melanoma sobre HAM10000.

Uso:
    # Entrenar DenseNet121 (default del YAML)
    python train.py

    # Especificar arquitectura y batch size
    python train.py --architecture resnet50 --batch-size 16

    # Limitar épocas
    python train.py --architecture mobilenetv3 --epochs 50

    # Reanudar entrenamiento desde un experimento previo
    python train.py --resume experiments/densenet121_20260916_164200

    # Solo evaluar un modelo ya entrenado
    python train.py --evaluate-only experiments/densenet121_20260916_164200/best_model.keras

    # Comparar resultados de todas las corridas
    python train.py --compare
"""

import argparse
import logging
import sys
import os
import inspect
import copy
from pathlib import Path

# Agregar este directorio al path para importar src/
sys.path.insert(0, str(Path(__file__).resolve().parent))


def setup_logger(log_file: str = None) -> logging.Logger:
    """Configura el logger de entrenamiento."""
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)

    # Evitar duplicar handlers si se llama más de una vez
    if logger.handlers:
        return logger

    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )

    # Consola
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(formatter)
    logger.addHandler(ch)

    # Archivo
    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def _load_config(config_path: str) -> dict:
    """Carga la configuración YAML."""
    import yaml

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Config no encontrado: {path}")

    with open(path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)


def _build_registry():
    """Construye y registra los builders de modelos."""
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

    return registry


def _find_resume_model(resume_dir: Path) -> tuple:
    """
    Busca el mejor modelo para reanudar en un directorio de experimento.

    Retorna (model_path, start_phase) donde start_phase es 'phase2'
    si phase1 ya se completó, o None si no se encontró nada.
    """
    # Buscar por fases (el run_id puede tener _phase1/_phase2 como sufijos)
    run_id = resume_dir.name

    # Caso 1: resume_dir apunta directamente a un directorio con best_model.keras
    direct_model = resume_dir / 'best_model.keras'
    if direct_model.exists():
        return direct_model, 'phase2'

    # Caso 2: buscar run_id_phase2, run_id_phase1
    phase2_dir = resume_dir.parent / f"{run_id}_phase2"
    phase1_dir = resume_dir.parent / f"{run_id}_phase1"

    if phase2_dir.exists() and (phase2_dir / 'best_model.keras').exists():
        return phase2_dir / 'best_model.keras', 'done'

    if phase1_dir.exists() and (phase1_dir / 'best_model.keras').exists():
        return phase1_dir / 'best_model.keras', 'phase2'

    # Caso 3: buscar cualquier best_model.keras en subdirectorios
    for p in sorted(resume_dir.rglob('best_model.keras')):
        if '_phase2' in str(p.parent):
            return p, 'done'
        elif '_phase1' in str(p.parent):
            return p, 'phase2'
        return p, 'phase2'

    return None, None


def run_training(args, config: dict, logger: logging.Logger):
    """Ejecuta el flujo completo de entrenamiento."""
    import numpy as np
    import tensorflow as tf
    from src.data.dataset_loader import DatasetLoader
    from src.data.class_weights import compute_weights
    from src.training.trainer import Trainer
    from src.training.callbacks import generate_run_id, build_callbacks, save_run_config
    from src.evaluation.metrics import evaluate_model
    from src.utils.gpu import setup_gpu
    from src.utils.seeds import fix_seeds

    # ── 1. Fijar semillas ──────────────────────────────────────────────
    seed = config.get('seed', 42)
    fix_seeds(seed)

    # ── 2. Hardware ────────────────────────────────────────────────────
    hw_info = setup_gpu(config)

    # ── 3. Registry y builder ──────────────────────────────────────────
    architecture = args.architecture or config.get('architecture', 'densenet121')
    registry = _build_registry()
    builder = registry.get(architecture)
    logger.info(f"Arquitectura seleccionada: {architecture}")
    logger.info(f"Arquitecturas disponibles: {registry.list_available()}")

    # ── 4. Datos ───────────────────────────────────────────────────────
    if args.no_augmented:
        config['use_augmented'] = False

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
    logger.info(f"Índice de melanoma ('mel'): {mel_index}")

    # ── 5. Class weights ───────────────────────────────────────────────
    class_weight_dict = None
    if config.get('class_weights', True):
        y_train = loader.get_train_labels()
        weight_config = config.get('class_weights', {})
        mode = weight_config.get('mode', 'balanced_original') if isinstance(weight_config, dict) else 'balanced_original'
        class_weight_dict = compute_weights(y_train, mode)
        logger.info(f"Class weights: {class_weight_dict}")

    # ── 6. Modelo ──────────────────────────────────────────────────────
    experiments_dir = config.get('experiments_dir', 'experiments')
    resume_phase = None

    if args.resume:
        # Reanudar desde checkpoint
        from src.training.trainer import SparseClassRecall
        from src.training.loss_functions import SparseFocalLoss
        resume_dir = Path(args.resume)
        model_path, resume_phase = _find_resume_model(resume_dir)

        if model_path is None:
            logger.error(f"No se encontró un modelo para reanudar en {resume_dir}")
            sys.exit(1)

        if resume_phase == 'done':
            logger.info("Ambas fases ya completadas. Pasando a evaluación.")
            best_model = tf.keras.models.load_model(
                model_path,
                custom_objects={
                    'SparseClassRecall': SparseClassRecall,
                    'SparseFocalLoss': SparseFocalLoss,
                }
            )
            best_model._loaded_model_path = str(best_model_path)
            # Saltar a evaluación
            _evaluate_and_finish(
                best_model, val_ds, test_ds, loader, mel_index,
                experiments_dir, resume_dir.name, logger
            )
            return

        logger.info(f"Reanudando desde: {model_path}")
        logger.info(f"Fase a ejecutar: {resume_phase}")
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={
                'SparseClassRecall': SparseClassRecall,
                'SparseFocalLoss': SparseFocalLoss,
            }
        )
        base_model = builder.get_base_model(model)
        run_id = resume_dir.name
    else:
        # Construir modelo nuevo
        input_shape = tuple(config.get('input_shape', [224, 224, 3]))
        n_clinical = int(config.get('clinical_features', {}).get('n_clinical', 0))
        if config.get('clinical_features', {}).get('enabled', False):
            n_clinical = 12
        build_kwargs = {'n_clinical': n_clinical} if 'n_clinical' in inspect.signature(builder.build).parameters else {}
        model = builder.build(input_shape, n_classes, **build_kwargs)
        base_model = builder.get_base_model(model)
        run_id = generate_run_id(architecture)

    total_params = model.count_params()
    logger.info(f"Modelo: {total_params:,} parámetros totales")

    # ── 7. Guardar configuración de la corrida ─────────────────────────
    split_csv = config.get('split', {}).get('csv')
    metadata = {
        'protocol': config.get('split', {}).get('protocol'),
        'split_hash': None,
        'total_params': int(model.count_params()),
        'trainable_params': int(sum(w.numpy().size for w in model.trainable_weights)),
    }
    if split_csv:
        from src.utils.hashing import compute_file_hash
        metadata['split_hash'] = compute_file_hash(Path(split_csv))
    save_run_config(config, run_id, experiments_dir,
                    label_map=loader.label_map, hw_info=hw_info,
                    metadata=metadata)

    # ── 8. Callbacks ───────────────────────────────────────────────────
    callbacks_conf = config.get('callbacks', {})
    y_val = np.concatenate([
        batch[1].numpy() for batch in val_ds
    ])

    if resume_phase == 'phase2':
        # Solo fase 2
        callbacks_p2_conf = copy.deepcopy(callbacks_conf)
        phase2_conf = config.get('phase2', {})
        callbacks_p2_conf['lr_schedule'] = phase2_conf.get('lr_schedule', 'plateau')
        callbacks_p2_conf['learning_rate'] = phase2_conf.get('learning_rate', 1e-4)
        callbacks_p2_conf.update({
            'lr_start': phase2_conf.get('lr_start', 1e-5),
            'lr_peak': phase2_conf.get('lr_peak', phase2_conf.get('learning_rate', 1e-4)),
            'lr_end': phase2_conf.get('lr_end', 1e-6),
            'warmup_epochs': phase2_conf.get('warmup_epochs', 2),
        })
        callbacks_p2_conf['epochs'] = config.get('phase2', {}).get('epochs', 60)
        callbacks_p2_conf['early_stopping']['patience'] = config.get('phase2', {}).get('patience', 12)
        callbacks_p2_conf['reduce_lr']['patience'] = config.get('phase2', {}).get('rlr_patience', 4)
        callbacks_p2_conf['reduce_lr']['factor'] = config.get('phase2', {}).get('rlr_factor', 0.3)
        callbacks_p2 = build_callbacks(
            callbacks_p2_conf, run_id + '_phase2', experiments_dir,
            val_ds=val_ds, y_val=y_val, mel_idx=mel_index
        )
        logger.info(f"Run ID (reanudado): {run_id}")

        trainer = Trainer(model, base_model, config, builder)
        histories = trainer.train_phase2_only(
            train_ds, val_ds,
            callbacks_phase2=callbacks_p2,
            class_weight_dict=class_weight_dict,
            mel_class_index=mel_index
        )
    else:
        # Entrenamiento completo (fase 1 + fase 2)
        callbacks_p1_conf = copy.deepcopy(callbacks_conf)
        callbacks_p1_conf['early_stopping']['patience'] = config.get('phase1', {}).get('patience', 5)
        callbacks_p1 = build_callbacks(
            callbacks_p1_conf, run_id + '_phase1', experiments_dir,
            val_ds=val_ds, y_val=y_val, mel_idx=mel_index
        )
        callbacks_p2_conf = copy.deepcopy(callbacks_conf)
        phase2_conf = config.get('phase2', {})
        callbacks_p2_conf['lr_schedule'] = phase2_conf.get('lr_schedule', 'plateau')
        callbacks_p2_conf['learning_rate'] = phase2_conf.get('learning_rate', 1e-4)
        callbacks_p2_conf.update({
            'lr_start': phase2_conf.get('lr_start', 1e-5),
            'lr_peak': phase2_conf.get('lr_peak', phase2_conf.get('learning_rate', 1e-4)),
            'lr_end': phase2_conf.get('lr_end', 1e-6),
            'warmup_epochs': phase2_conf.get('warmup_epochs', 2),
        })
        callbacks_p2_conf['epochs'] = config.get('phase2', {}).get('epochs', 60)
        callbacks_p2_conf['early_stopping']['patience'] = config.get('phase2', {}).get('patience', 12)
        callbacks_p2_conf['reduce_lr']['patience'] = config.get('phase2', {}).get('rlr_patience', 4)
        callbacks_p2_conf['reduce_lr']['factor'] = config.get('phase2', {}).get('rlr_factor', 0.3)
        callbacks_p2 = build_callbacks(
            callbacks_p2_conf, run_id + '_phase2', experiments_dir,
            val_ds=val_ds, y_val=y_val, mel_idx=mel_index
        )

        logger.info(f"Run ID: {run_id}")
        logger.info(f"Resultados en: {experiments_dir}/{run_id}_phase*/")

        trainer = Trainer(model, base_model, config, builder)
        histories = trainer.train(
            train_ds, val_ds,
            callbacks_phase1=callbacks_p1,
            callbacks_phase2=callbacks_p2,
            class_weight_dict=class_weight_dict,
            mel_class_index=mel_index
        )

    if args.skip_test:
        logger.info("Evaluación de test omitida (--skip-test); se conservaron los checkpoints.")
        return

    # ── 9. Evaluar sobre test ──────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("EVALUACIÓN SOBRE SET DE TEST")
    logger.info("=" * 60)

    # Cargar el mejor modelo guardado por checkpoint
    best_phase = 'phase2' if histories.get('phase2') else 'phase1'
    best_model_path = Path(experiments_dir) / f"{run_id}_{best_phase}" / 'best_model.keras'

    if best_model_path.exists():
        logger.info(f"Cargando mejor modelo: {best_model_path}")
        from src.training.trainer import SparseClassRecall
        from src.training.loss_functions import SparseFocalLoss
        best_model = tf.keras.models.load_model(
            best_model_path,
            custom_objects={
                'SparseClassRecall': SparseClassRecall,
                'SparseFocalLoss': SparseFocalLoss,
            }
        )
    else:
        logger.warning("No se encontró checkpoint. Evaluando modelo actual.")
        best_model = model

    _evaluate_and_finish(
        best_model, val_ds, test_ds, loader, mel_index,
        experiments_dir, run_id, logger
    )

def _evaluate_and_finish(model, val_ds, test_ds, loader, mel_index,
                         experiments_dir, run_id, logger):
    """Evalúa el modelo y guarda resultados."""
    import json
    from src.evaluation.metrics import evaluate_model

    eval_dir = Path(experiments_dir) / run_id
    eval_dir.mkdir(parents=True, exist_ok=True)

    summary = evaluate_model(
        model, test_ds, val_ds=val_ds,
        label_map=loader.label_map,
        output_dir=eval_dir,
        mel_class_index=mel_index,
        mel_threshold_enabled=True,
        loaded_model_path=getattr(model, '_loaded_model_path', None),
        tta=False,
        prior_alpha=0.0,
    )

    run_config_path = eval_dir / 'run_config.json'
    if run_config_path.exists() and summary.get('mel_threshold'):
        with run_config_path.open('r', encoding='utf-8') as handle:
            run_config = json.load(handle)
        run_config['mel_threshold'] = summary['mel_threshold']
        run_config['checkpoint_path'] = summary.get('loaded_model_path')
        run_config['tta'] = False
        run_config['prior_alpha'] = 0.0
        with run_config_path.open('w', encoding='utf-8') as handle:
            json.dump(run_config, handle, indent=2)

    logger.info(f"Accuracy: {summary['accuracy']:.4f}")
    if 'recall_melanoma' in summary:
        logger.info(f"Recall Melanoma: {summary['recall_melanoma']:.4f}")
    logger.info(f"F1 Macro: {summary['macro_avg']['f1_score']:.4f}")
    logger.info(f"Reportes guardados en: {eval_dir}")
    logger.info("Entrenamiento finalizado.")


def run_compare(logger: logging.Logger, experiments_dir: str = 'experiments'):
    """Ejecuta la comparación entre arquitecturas."""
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
        description='Entrenamiento de modelos CNN para clasificación de melanoma (HAM10000)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python train.py                                    # Entrenar con config default
  python train.py --architecture resnet50             # Entrenar ResNet50
  python train.py --batch-size 16 --epochs 50         # Overrides
  python train.py --resume experiments/densenet121_*  # Reanudar
  python train.py --evaluate-only path/best_model.keras --architecture densenet121
  python train.py --compare                           # Comparar corridas
        """
    )
    parser.add_argument(
        '--architecture', type=str, default=None,
        help='Arquitectura: cnn_bilstm, densenet121_bilstm, densenet121, resnet50, mobilenetv3'
    )
    parser.add_argument(
        '--config', type=str, default='config/training_config.yaml',
        help='Ruta al archivo de configuración'
    )
    parser.add_argument(
        '--batch-size', type=int, default=None,
        help='Override del batch size (default: del YAML)'
    )
    parser.add_argument(
        '--epochs', type=int, default=None,
        help='Override del número máximo de épocas (default: del YAML)'
    )
    parser.add_argument(
        '--protocol', choices=('grouped', 'random'), default=None,
        help='Override del protocolo y CSV de split (grouped=B, random=A)'
    )
    parser.add_argument(
        '--no-augmented', action='store_true',
        help='No usar imágenes aumentadas en el training'
    )
    parser.add_argument(
        '--resume', type=str, default=None,
        help='Directorio de experimento desde el que reanudar entrenamiento'
    )
    parser.add_argument(
        '--compare', action='store_true',
        help='Comparar resultados de todas las corridas existentes'
    )
    parser.add_argument(
        '--evaluate-only', type=str, default=None,
        help='Solo evaluar un modelo ya entrenado (ruta al .keras)'
    )
    parser.add_argument(
        '--skip-test', action='store_true',
        help='No evaluar test; usar durante diagnósticos y selección en validation'
    )

    args = parser.parse_args()

    # Logger
    logger = setup_logger(log_file='logs/training.log')

    if args.compare:
        config = _load_config(args.config)
        run_compare(logger, config.get('experiments_dir', 'experiments'))
        return

    # Cargar configuración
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
        # Modo evaluación sobre un modelo existente
        import tensorflow as tf
        from src.data.dataset_loader import DatasetLoader
        from src.evaluation.metrics import evaluate_model
        from src.utils.seeds import fix_seeds

        fix_seeds(config.get('seed', 42))

        architecture = args.architecture or config.get('architecture', 'densenet121')
        registry = _build_registry()
        builder = registry.get(architecture)

        preprocess_fn = builder.get_preprocess_fn()
        loader = DatasetLoader(config, preprocess_fn)
        _, val_ds, test_ds = loader.build()

        from src.training.trainer import SparseClassRecall
        from src.training.loss_functions import SparseFocalLoss
        model = tf.keras.models.load_model(
            args.evaluate_only,
            custom_objects={
                'SparseClassRecall': SparseClassRecall,
                'SparseFocalLoss': SparseFocalLoss,
            }
        )
        model_path = Path(args.evaluate_only)
        eval_dir = model_path.parent

        summary = evaluate_model(
            model, test_ds,
            label_map=loader.label_map,
            output_dir=eval_dir,
            mel_class_index=loader.mel_class_index,
            val_ds=val_ds,
            mel_threshold_enabled=False,
            loaded_model_path=str(model_path),
            tta=False,
            prior_alpha=0.0,
        )
        logger.info(f"Evaluación completada. Resultados en: {eval_dir}")
        return

    # Modo entrenamiento completo
    run_training(args, config, logger)


if __name__ == '__main__':
    main()
