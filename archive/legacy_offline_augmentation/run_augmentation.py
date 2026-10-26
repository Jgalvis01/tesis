"""
Script CLI para ejecutar el aumento de datos sobre imágenes ya pre-procesadas.

Uso:
    # Augmentation básica (3 variantes por imagen)
    python scripts/run_augmentation.py data/processed/ham10000

    # Especificar número de variantes
    python scripts/run_augmentation.py data/processed/ham10000 --variants 5

    # Con balanceo de clases (requiere CSV de metadata)
    python scripts/run_augmentation.py data/processed/ham10000 --variants 3 --metadata data/raw/ham10000/HAM10000_metadata.csv

    # Control de workers y carpeta de salida
    python scripts/run_augmentation.py data/processed/ham10000 --variants 5 --workers 8 --output data/augmented/ham10000/train
"""

import argparse
from pathlib import Path
import sys
import time
import os
import json

# Agregar src al path para importar
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline.config_loader import ConfigLoader
from src.augmentation.engine import AugmentationEngine
from src.augmentation.class_balancer import ClassBalancer
from src.utils.logging_utils import setup_logger


def _load_labels_from_metadata(metadata_path: Path, image_ids: list) -> dict:
    """
    Carga las etiquetas (dx) del CSV de metadata de HAM10000
    y las vincula con los image_ids de las imágenes pre-procesadas.
    
    Args:
        metadata_path: Ruta al CSV de metadata (HAM10000_metadata.csv).
        image_ids: Lista de IDs de las imágenes procesadas (sin extensión).
    
    Returns:
        Diccionario {image_id: label} para las imágenes encontradas.
    """
    import pandas as pd
    
    df = pd.read_csv(metadata_path)
    
    # HAM10000 usa 'image_id' y 'dx' como columnas
    if 'image_id' not in df.columns or 'dx' not in df.columns:
        raise ValueError(
            f"El CSV de metadata debe tener columnas 'image_id' y 'dx'. "
            f"Columnas encontradas: {list(df.columns)}"
        )
    
    # Crear mapping image_id → dx
    meta_map = dict(zip(df['image_id'].astype(str), df['dx']))
    
    # Vincular solo las imágenes que existen en el directorio procesado
    labels = {}
    not_found = []
    for img_id in image_ids:
        if img_id in meta_map:
            labels[img_id] = meta_map[img_id]
        else:
            not_found.append(img_id)
    
    return labels, not_found


def _scan_images(input_dir: Path) -> list:
    """
    Escanea el directorio de imágenes pre-procesadas.
    
    Args:
        input_dir: Carpeta con las imágenes pre-procesadas.
    
    Returns:
        Lista de diccionarios {'id': str, 'path': str} por cada imagen encontrada.
    """
    valid_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
    references = []
    
    for f in sorted(input_dir.iterdir()):
        if f.is_file() and f.suffix.lower() in valid_extensions:
            references.append({
                'id': f.stem,
                'path': str(f)
            })
    
    return references


def augment_single(ref: dict, aug_config: dict, n_variants: int, output_dir: Path) -> list:
    """
    Aumenta una sola imagen. Función independiente para ser llamada en paralelo.
    Cada worker construye su propio AugmentationEngine (no son serializables entre procesos).
    
    Args:
        ref: Diccionario {'id': str, 'path': str} de la imagen fuente.
        aug_config: Sección 'augmentation' del config YAML.
        n_variants: Número de variantes a generar para esta imagen.
        output_dir: Carpeta de salida.
    
    Returns:
        Lista de registros de manifest (uno por variante generada).
    """
    import cv2
    import numpy as np
    from src.io.writers import ImageWriter
    
    records = []
    
    try:
        # Leer la imagen pre-procesada (ya está en 224×224 uint8)
        bgr = cv2.imread(ref['path'])
        if bgr is None:
            return [{
                'original_path': ref['path'],
                'output_path': '',
                'applied_stages': [],
                'parameters': {},
                'warnings': [f"Error: No se pudo leer {ref['path']}"]
            }]
        
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        
        # Construir el motor de augmentation (uno por worker)
        engine = AugmentationEngine(aug_config)
        
        # Generar N variantes
        variants = engine.augment(image, n_variants=n_variants)
        
        for i, variant in enumerate(variants):
            out_filename = f"{ref['id']}_aug_{i:03d}.png"
            out_path = output_dir / out_filename
            ImageWriter.save(variant, out_path)
            
            records.append({
                'original_path': ref['path'],
                'output_path': str(out_path),
                'applied_stages': ['augmentation'],
                'parameters': {
                    'variant_index': i,
                    'source_image': ref['id'],
                    'transforms': engine.get_transform_names()
                },
                'warnings': []
            })
    except Exception as e:
        records.append({
            'original_path': ref.get('path', ''),
            'output_path': '',
            'applied_stages': [],
            'parameters': {},
            'warnings': [f"Error: {str(e)}"]
        })
    
    return records


def main():
    parser = argparse.ArgumentParser(
        description='Ejecutar Aumento de Datos sobre imágenes pre-procesadas'
    )
    parser.add_argument(
        'input', type=str,
        help='Ruta a la carpeta con imágenes pre-procesadas (ej. data/processed/ham10000)'
    )
    parser.add_argument(
        '--config', type=str, default='config/pipeline_config.yaml',
        help='Ruta al archivo de configuración'
    )
    parser.add_argument(
        '--variants', type=int, default=None,
        help='Número de variantes por imagen (override del YAML, default: 3)'
    )
    parser.add_argument(
        '--metadata', type=str, default=None,
        help='CSV de metadata para activar balanceo de clases (ej. HAM10000_metadata.csv)'
    )
    parser.add_argument(
        '--workers', type=int, default=-1,
        help='Número de workers paralelos (-1 = todos los cores)'
    )
    parser.add_argument(
        '--output', type=str, default=None,
        help='Carpeta de salida (default: data/augmented/<dataset>/train/)'
    )

    args = parser.parse_args()
    input_path = Path(args.input)

    # ── Logger ──────────────────────────────────────────────────────────
    logger = setup_logger('augmentation_cli', log_file='logs/augmentation.log')
    logger.info("Iniciando pipeline de aumento de datos...")

    # ── Validar entrada ─────────────────────────────────────────────────
    if not input_path.is_dir():
        logger.error(f"La entrada no es un directorio válido: {input_path}")
        sys.exit(1)

    # ── Cargar configuración ────────────────────────────────────────────
    try:
        config = ConfigLoader.load(args.config)
        logger.info("Configuración cargada correctamente.")
    except Exception as e:
        logger.error(f"Error cargando configuración: {e}")
        sys.exit(1)

    aug_config = config.get('augmentation', {})
    if not aug_config.get('active', False):
        logger.warning("Augmentation está desactivado en el YAML (active: false). Finalizando.")
        sys.exit(0)

    # ── Escanear imágenes ───────────────────────────────────────────────
    references = _scan_images(input_path)
    total = len(references)
    logger.info(f"Se encontraron {total} imágenes pre-procesadas para aumentar.")

    if total == 0:
        logger.warning("No se encontraron imágenes. Verificá la ruta de entrada.")
        sys.exit(0)

    # ── Determinar variantes por imagen ─────────────────────────────────
    base_variants = args.variants or aug_config.get('n_variants_per_image', 3)
    
    # Plan de augmentation: {image_id: n_variants}
    augmentation_plan = {}
    
    if args.metadata and aug_config.get('class_balance', {}).get('active', False):
        # ── Con balanceo de clases ──────────────────────────────────────
        logger.info(f"Balanceo de clases activado. Leyendo metadata de: {args.metadata}")
        metadata_path = Path(args.metadata)
        
        if not metadata_path.exists():
            logger.error(f"Archivo de metadata no encontrado: {metadata_path}")
            sys.exit(1)
        
        image_ids = [ref['id'] for ref in references]
        labels, not_found = _load_labels_from_metadata(metadata_path, image_ids)
        
        if not_found:
            logger.warning(
                f"{len(not_found)} imágenes no tienen metadata asociada. "
                f"Se les asignarán {base_variants} variantes base."
            )
        
        # Calcular plan de balanceo para imágenes con label
        strategy = aug_config.get('class_balance', {}).get('strategy', 'oversample')
        balanced_plan = ClassBalancer.compute_augmentation_plan(
            labels, base_variants=base_variants, strategy=strategy
        )
        
        # Unificar: imágenes con label usan el plan balanceado, el resto usa base
        for ref in references:
            augmentation_plan[ref['id']] = balanced_plan.get(ref['id'], base_variants)
        
        # Reportar distribución
        from collections import Counter
        label_counts = Counter(labels.values())
        logger.info(f"Distribución de clases: {dict(label_counts)}")
        
        variant_by_class = {}
        for img_id, n_var in balanced_plan.items():
            label = labels[img_id]
            if label not in variant_by_class:
                variant_by_class[label] = n_var
            variant_by_class[label] = n_var
        logger.info(f"Variantes por clase: {variant_by_class}")
    else:
        # ── Sin balanceo: variantes fijas para todas ────────────────────
        for ref in references:
            augmentation_plan[ref['id']] = base_variants
        logger.info(f"Variantes fijas por imagen: {base_variants}")

    total_output = sum(augmentation_plan.values())
    logger.info(f"Total de imágenes aumentadas a generar: {total_output}")

    # ── Preparar salida ─────────────────────────────────────────────────
    dataset_name = config.get('dataset', 'unknown_dataset')
    if args.output:
        output_dir = Path(args.output)
    else:
        output_dir = Path(f'data/augmented/{dataset_name}/train')
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info(f"Carpeta de salida: {output_dir}")

    # ── Procesamiento paralelo ──────────────────────────────────────────
    from joblib import Parallel, delayed

    n_workers = args.workers if args.workers != -1 else os.cpu_count()
    logger.info(f"Procesando con {n_workers} workers en paralelo...")

    start_time = time.time()

    all_results = Parallel(n_jobs=n_workers, backend='loky', verbose=10)(
        delayed(augment_single)(
            ref, aug_config, augmentation_plan[ref['id']], output_dir
        )
        for ref in references
    )

    elapsed = time.time() - start_time

    # ── Generar manifest ────────────────────────────────────────────────
    manifest_path = output_dir / 'augmentation_manifest.json'
    all_records = []
    errors = 0

    for result_list in all_results:
        for record in result_list:
            if record['warnings']:
                errors += 1
            all_records.append(record)

    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(all_records, f, indent=4, ensure_ascii=False)

    # ── Resumen ─────────────────────────────────────────────────────────
    successful = len(all_records) - errors
    logger.info(f"Aumento completado en {elapsed:.1f}s")
    logger.info(f"  Imágenes fuente: {total}")
    logger.info(f"  Variantes generadas: {successful} exitosas, {errors} errores")
    logger.info(f"  Carpeta de salida: {output_dir}")
    logger.info(f"  Manifest: {manifest_path}")
    logger.info("Pipeline de augmentation finalizado.")


if __name__ == '__main__':
    main()
