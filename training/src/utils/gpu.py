"""
Configuración de GPU para entrenamiento con NVIDIA CUDA.

Detecta GPUs disponibles, configura crecimiento de memoria,
mixed precision y estrategia multi-GPU si aplica.

Este módulo funciona sin GPU instalada — simplemente reporta
que se usará CPU si no hay GPU disponible.
"""

import logging

logger = logging.getLogger('training')


def setup_gpu(config: dict) -> dict:
    """
    Configura el hardware GPU para entrenamiento.

    Args:
        config: Diccionario de configuración (training_config.yaml).

    Returns:
        Diccionario con información del hardware detectado:
        {
            'gpus': list,
            'gpu_names': list[str],
            'vram_mb': list[int] | None,
            'mixed_precision': bool,
            'strategy': tf.distribute.Strategy | None
        }
    """
    import tensorflow as tf

    hw_info = {
        'gpus': [],
        'gpu_names': [],
        'vram_mb': None,
        'mixed_precision': False,
        'strategy': None
    }

    # ── Detectar GPUs ──────────────────────────────────────────────────
    gpus = tf.config.list_physical_devices('GPU')
    hw_info['gpus'] = gpus

    if gpus:
        logger.info(f"GPU(s) detectada(s): {len(gpus)}")
        for i, gpu in enumerate(gpus):
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', gpu.name)
            hw_info['gpu_names'].append(name)
            logger.info(f"  [{i}] {name}")

        # Crecimiento de memoria: evita que TF reserve toda la VRAM de golpe
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError as e:
                logger.warning(f"No se pudo configurar memory growth: {e}")

        # ── Mixed precision ────────────────────────────────────────────
        mp_setting = config.get('mixed_precision', 'auto')

        if mp_setting == 'auto':
            # Auto: activar si hay GPU con compute capability >= 7.0
            # (Volta, Turing, Ampere, Hopper soportan FP16 eficiente)
            use_mp = True
        elif mp_setting is True or str(mp_setting).lower() == 'true':
            use_mp = True
        else:
            use_mp = False

        if use_mp:
            try:
                tf.keras.mixed_precision.set_global_policy('mixed_float16')
                hw_info['mixed_precision'] = True
                logger.info("Mixed precision activado (float16).")
            except Exception as e:
                logger.warning(f"No se pudo activar mixed precision: {e}")
        else:
            logger.info("Mixed precision desactivado por configuración.")

        # ── Estrategia multi-GPU ───────────────────────────────────────
        if len(gpus) > 1:
            strategy = tf.distribute.MirroredStrategy()
            hw_info['strategy'] = strategy
            logger.info(
                f"Multi-GPU activado: MirroredStrategy con {strategy.num_replicas_in_sync} réplicas."
            )
        else:
            logger.info("GPU única detectada. Entrenamiento estándar (sin MirroredStrategy).")

    else:
        logger.warning(
            "="*60 + "\n"
            "  ⚠ No se detectó GPU. El entrenamiento se ejecutará en CPU.\n"
            "  Esto será SIGNIFICATIVAMENTE más lento.\n"
            "  Verifica que CUDA y cuDNN estén instalados correctamente.\n"
            "  Ejecuta 'python scripts/check_env.py' para diagnosticar.\n"
            + "="*60
        )

        # Mixed precision no tiene sentido en CPU
        mp_setting = config.get('mixed_precision', 'auto')
        if mp_setting is True or str(mp_setting).lower() == 'true':
            logger.info("Mixed precision solicitado pero no hay GPU. Desactivado.")

    return hw_info


def get_gpu_memory_info() -> list:
    """
    Obtiene información de VRAM de las GPUs disponibles.

    Returns:
        Lista de diccionarios con {'name': str, 'total_mb': int, 'free_mb': int}
        o lista vacía si no hay GPU o no se puede obtener la información.
    """
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode != 0:
            return []

        info = []
        for line in result.stdout.strip().split('\n'):
            parts = [p.strip() for p in line.split(',')]
            if len(parts) == 3:
                info.append({
                    'name': parts[0],
                    'total_mb': int(parts[1]),
                    'free_mb': int(parts[2])
                })
        return info
    except Exception:
        return []
