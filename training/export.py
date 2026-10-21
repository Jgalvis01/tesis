"""
Exportación del modelo entrenado para inferencia/deployment.

Genera:
  - best_model.keras     → copia del mejor checkpoint
  - model.tflite         → modelo cuantizado para edge/mobile
  - saved_model/         → formato SavedModel de TensorFlow
  - model_config.json    → metadata del modelo (arquitectura, label_map, métricas)
  - label_map.json       → mapeo clase → índice

Uso:
    # Exportar el mejor modelo de un experimento
    python export.py experiments/densenet121_20260924_phase2/best_model.keras

    # Especificar directorio de salida
    python export.py experiments/densenet121_*/best_model.keras --output-dir deployment/

    # Especificar arquitectura (necesario para model_config.json)
    python export.py model.keras --architecture densenet121
"""

import argparse
import json
import shutil
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main():
    parser = argparse.ArgumentParser(
        description='Exportar modelo entrenado para inferencia/deployment'
    )
    parser.add_argument(
        'model_path', type=str,
        help='Ruta al archivo .keras del mejor modelo'
    )
    parser.add_argument(
        '--architecture', type=str, default=None,
        help='Arquitectura del modelo (se auto-detecta del run_id si es posible)'
    )
    parser.add_argument(
        '--config', type=str, default='config/training_config.yaml',
        help='Ruta al archivo de configuración'
    )
    parser.add_argument(
        '--output-dir', type=str, default=None,
        help='Directorio de salida (default: deployment/ junto al modelo)'
    )
    parser.add_argument(
        '--no-tflite', action='store_true',
        help='No generar modelo TFLite'
    )
    parser.add_argument(
        '--no-savedmodel', action='store_true',
        help='No generar SavedModel'
    )

    args = parser.parse_args()

    # Logger
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)
    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(ch)

    model_path = Path(args.model_path)
    if not model_path.exists():
        logger.error(f"Modelo no encontrado: {model_path}")
        sys.exit(1)

    # Auto-detectar arquitectura del nombre del directorio padre
    architecture = args.architecture
    if architecture is None:
        parent_name = model_path.parent.name
        for arch in ['densenet121_bilstm', 'cnn_bilstm', 'densenet121', 'resnet50', 'mobilenetv3']:
            if arch in parent_name:
                architecture = arch
                break
        if architecture is None:
            architecture = 'densenet121'
            logger.warning(
                f"No se pudo detectar la arquitectura del path. "
                f"Usando '{architecture}'. Usa --architecture para especificar."
            )

    # Cargar config
    import yaml
    config_path = Path(args.config)
    config = {}
    if config_path.exists():
        with open(config_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

    # Directorio de salida
    if args.output_dir:
        deploy_dir = Path(args.output_dir)
    else:
        deploy_dir = model_path.parent.parent / 'deployment'
    deploy_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Exportando modelo: {model_path}")
    logger.info(f"Arquitectura: {architecture}")
    logger.info(f"Directorio de salida: {deploy_dir}")

    # Cargar modelo
    import tensorflow as tf
    from src.training.trainer import SparseClassRecall
    from src.training.loss_functions import SparseFocalLoss

    model = tf.keras.models.load_model(
        model_path,
        custom_objects={
            'SparseClassRecall': SparseClassRecall,
            'SparseFocalLoss': SparseFocalLoss,
        }
    )

    # ── 1. Copiar .keras ───────────────────────────────────────────────
    keras_dest = deploy_dir / 'best_model.keras'
    shutil.copy2(model_path, keras_dest)
    logger.info(f"  .keras copiado: {keras_dest}")

    # ── 2. TFLite ──────────────────────────────────────────────────────
    if not args.no_tflite:
        try:
            converter = tf.lite.TFLiteConverter.from_keras_model(model)
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            tflite_model = converter.convert()

            tflite_path = deploy_dir / 'model.tflite'
            with open(tflite_path, 'wb') as f:
                f.write(tflite_model)

            size_mb = len(tflite_model) / (1024 ** 2)
            logger.info(f"  TFLite: {tflite_path} ({size_mb:.1f} MB)")
        except Exception as e:
            logger.warning(f"  No se pudo generar TFLite: {e}")

    # ── 3. SavedModel ──────────────────────────────────────────────────
    if not args.no_savedmodel:
        try:
            savedmodel_dir = deploy_dir / 'saved_model'
            model.export(str(savedmodel_dir))
            logger.info(f"  SavedModel: {savedmodel_dir}")
        except Exception as e:
            logger.warning(f"  No se pudo generar SavedModel: {e}")

    # ── 4. Label map ───────────────────────────────────────────────────
    # Intentar leer del run_config o evaluation_summary
    label_map = None
    run_config_path = model_path.parent.parent / (
        model_path.parent.name.rsplit('_phase', 1)[0]
    ) / 'run_config.json'

    # Buscar label_map.json o evaluation_summary.json
    for search_dir in [model_path.parent, model_path.parent.parent]:
        for fname in ['label_map.json', 'run_config.json', 'evaluation_summary.json']:
            fpath = search_dir / fname
            if fpath.exists():
                with open(fpath, 'r') as f:
                    data = json.load(f)
                if 'label_map' in data:
                    label_map = data['label_map']
                    break
        if label_map:
            break

    # Fallback: label_map por defecto de HAM10000
    if label_map is None:
        label_map = {
            "akiec": 0, "bcc": 1, "bkl": 2, "df": 3,
            "mel": 4, "nv": 5, "vasc": 6
        }
        logger.info("  Usando label_map por defecto de HAM10000")

    label_map_path = deploy_dir / 'label_map.json'
    with open(label_map_path, 'w') as f:
        json.dump(label_map, f, indent=2)
    logger.info(f"  Label map: {label_map_path}")

    # ── 5. Model config ────────────────────────────────────────────────
    input_shape = list(config.get('input_shape', [224, 224, 3]))
    class_names = [k for k, _ in sorted(label_map.items(), key=lambda x: x[1])]

    # Mapeo arquitectura → preprocess_fn string
    preprocess_fn_map = {
        'cnn_bilstm': 'tf.image.per_image_standardization',
        'densenet121_bilstm': 'tf.keras.applications.densenet.preprocess_input',
        'densenet121': 'tf.keras.applications.densenet.preprocess_input',
        'resnet50': 'tf.keras.applications.resnet50.preprocess_input',
        'mobilenetv3': 'tf.keras.applications.mobilenet_v3.preprocess_input',
    }

    model_config = {
        'architecture': architecture,
        'input_shape': input_shape,
        'n_classes': len(label_map),
        'preprocess_fn': preprocess_fn_map.get(architecture, 'unknown'),
        'label_map': label_map,
        'mel_class_index': label_map.get('mel', 4),
        'class_names': class_names,
    }
    clinical = config.get('clinical_features', {})
    if clinical.get('enabled') and clinical.get('scaler'):
        scaler_path = Path(clinical['scaler'])
        if scaler_path.exists():
            shutil.copy2(scaler_path, deploy_dir / 'abcd_scaler.joblib')
            model_config['abcd_scaler'] = 'abcd_scaler.joblib'
        else:
            logger.error(f"ABCD scaler configured but not found: {scaler_path}")
            raise FileNotFoundError(scaler_path)
    summary_path = model_path.parent.parent / 'summary.json'
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding='utf-8'))
        if 'mel_threshold' in summary:
            model_config['mel_threshold'] = summary['mel_threshold']

    config_path = deploy_dir / 'model_config.json'
    with open(config_path, 'w') as f:
        json.dump(model_config, f, indent=2)
    logger.info(f"  Model config: {config_path}")

    logger.info("=" * 60)
    logger.info("EXPORTACIÓN COMPLETADA")
    logger.info(f"Archivos en: {deploy_dir}")
    logger.info("=" * 60)


if __name__ == '__main__':
    main()
