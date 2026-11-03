import argparse
from pathlib import Path
import sys
import time
import os

# Agregar src al path para importar
sys.path.append(str(Path(__file__).resolve().parent.parent))

from src.pipeline.config_loader import ConfigLoader
from src.pipeline.stage_registry import StageRegistry
from src.pipeline.orchestrator import Orchestrator
from src.preprocessing.resize import Resizer
from src.preprocessing.denoise import Denoiser
from src.preprocessing.contrast import ContrastEnhancer
from src.preprocessing.normalize import Normalizer
from src.preprocessing.roi_segmentation import ROISegmenter
from src.utils.logging_utils import setup_logger


def _build_registry():
    """Construye un registry nuevo (necesario para cada worker en paralelo)."""
    reg = StageRegistry()
    reg.register('resize', Resizer.apply)
    reg.register('denoise', Denoiser.apply)
    reg.register('contrast', ContrastEnhancer.apply)
    reg.register('normalize', Normalizer.apply)
    reg.register('roi_segmentation', ROISegmenter.apply)
    return reg


def process_single(ref: dict, config: dict, output_dir: Path) -> dict | None:
    """
    Procesa una sola imagen. Función independiente para ser llamada en paralelo.
    Cada worker construye su propio registry y orchestrator (no son serializables).
    """
    from src.ingestion.single_image_loader import SingleImageLoader
    from src.io.writers import ImageWriter

    try:
        registry = _build_registry()
        orchestrator = Orchestrator(config, registry)
        
        img_path = ref['path']
        image = SingleImageLoader(img_path).load()
        processed_image = orchestrator.process_image(image, save_to_disk=True)
        
        out_path = output_dir / f"{ref['id']}.png"
        ImageWriter.save(processed_image, out_path)
        
        return {
            'original_path': img_path,
            'output_path': str(out_path),
            'applied_stages': ["resize", "denoise", "contrast"],
            'parameters': {},
            'warnings': []
        }
    except Exception as e:
        return {
            'original_path': ref.get('path', ''),
            'output_path': '',
            'applied_stages': [],
            'parameters': {},
            'warnings': [f"Error: {str(e)}"]
        }


def main():
    parser = argparse.ArgumentParser(description='Ejecutar Pipeline de Preprocesamiento de Imágenes Cutáneas')
    parser.add_argument('input', type=str, help='Ruta a una imagen o a una carpeta')
    parser.add_argument('--config', type=str, default='config/pipeline_config.yaml',
                        help='Ruta al archivo de configuración')
    parser.add_argument('--output-dir', type=str, default=None,
                        help='Directorio de salida opcional (por defecto data/processed/<dataset>)')
    parser.add_argument('--workers', type=int, default=-1,
                        help='Número de workers paralelos (-1 = todos los cores)')
    
    args = parser.parse_args()
    input_path = Path(args.input)
    
    # Inicializar Logger
    logger = setup_logger('preproc_cli', log_file='logs/preprocessing.log')
    logger.info("Iniciando pipeline de preprocesamiento...")
    
    # Cargar Configuración
    try:
        config = ConfigLoader.load(args.config)
        logger.info("Configuración cargada correctamente.")
    except Exception as e:
        logger.error(f"Error cargando configuración: {e}")
        sys.exit(1)
    
    # ── Modo imagen única ────────────────────────────────────────────────
    if input_path.is_file():
        logger.info(f"Modo Imagen Única detectado: {input_path}")
        from src.ingestion.single_image_loader import SingleImageLoader
        from src.io.writers import ImageWriter

        registry = _build_registry()
        orchestrator = Orchestrator(config, registry)
        
        image = SingleImageLoader(input_path).load()
        processed_image = orchestrator.process_image(image, save_to_disk=True)
        
        output_dir = Path('data/processed/inference')
        out_path = output_dir / f"{input_path.stem}_processed.png"
        ImageWriter.save(processed_image, out_path)
        logger.info(f"Imagen procesada guardada en {out_path}")
    
    # ── Modo carpeta / lote ──────────────────────────────────────────────
    elif input_path.is_dir():
        logger.info(f"Modo Carpeta detectado: {input_path}")
        from src.ingestion.batch_loader import BatchLoader
        from src.io.manifest import ManifestGenerator
        from joblib import Parallel, delayed

        loader = BatchLoader(input_path)
        references = loader.scan()
        total = len(references)
        logger.info(f"Se encontraron {total} imágenes para procesar.")
        
        if total == 0:
            logger.warning("No se encontraron imágenes. Verificá extensiones (.jpg, .jpeg, .png).")
            sys.exit(0)
        
        dataset_name = config.get('dataset', 'unknown_dataset')
        cfg_out_dir = config.get('output', {}).get('output_dir')
        if args.output_dir:
            output_dir = Path(args.output_dir)
        elif cfg_out_dir:
            output_dir = Path(cfg_out_dir)
        else:
            output_dir = Path(f'data/processed/{dataset_name}')
        output_dir.mkdir(parents=True, exist_ok=True)
        
        n_workers = args.workers if args.workers != -1 else os.cpu_count()
        logger.info(f"Procesando con {n_workers} workers en paralelo...")

        start_time = time.time()

        # Procesamiento paralelo con joblib
        results = Parallel(n_jobs=n_workers, backend='loky', verbose=10)(
            delayed(process_single)(ref, config, output_dir)
            for ref in references
        )

        elapsed = time.time() - start_time
        
        # Generar manifest con todos los resultados
        manifest = ManifestGenerator(output_dir / 'manifest.json')
        errors = 0
        for r in results:
            if r and r['warnings']:
                errors += 1
            if r:
                manifest.add_record(
                    original_path=r['original_path'],
                    output_path=r['output_path'],
                    applied_stages=r['applied_stages'],
                    parameters=r['parameters'],
                    warnings=r['warnings']
                )
        manifest.save()
        
        logger.info(f"Procesamiento completado en {elapsed:.1f}s ({total - errors}/{total} exitosas, {errors} errores)")
        logger.info(f"Imágenes guardadas en: {output_dir}")
        logger.info(f"Manifest guardado en: {output_dir / 'manifest.json'}")
    
    else:
        logger.error("Entrada no es un archivo ni un directorio válido.")
        sys.exit(1)
    
    logger.info("Pipeline finalizado.")


if __name__ == '__main__':
    main()
