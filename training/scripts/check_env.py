"""
Verificación del entorno para entrenamiento con GPU NVIDIA.

Ejecutar en el equipo con GPU antes de entrenar:
    cd training
    python scripts/check_env.py

Verifica:
  1. Versión de Python (≥3.10)
  2. TensorFlow instalado y versión
  3. CUDA y cuDNN detectados
  4. GPU(s) NVIDIA detectada(s) por TensorFlow
  5. VRAM disponible
  6. Existencia del dataset en la ruta configurada
  7. Existencia de directorios de salida
  8. Dependencias de requirements.txt instaladas
"""

import sys
import os
import importlib
from pathlib import Path

# Colores para la terminal
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
CYAN = '\033[96m'
RESET = '\033[0m'
BOLD = '\033[1m'


def ok(msg):
    print(f"  {GREEN}✓{RESET} {msg}")


def fail(msg):
    print(f"  {RED}✗{RESET} {msg}")


def warn(msg):
    print(f"  {YELLOW}⚠{RESET} {msg}")


def header(msg):
    print(f"\n{BOLD}{CYAN}{'─'*60}{RESET}")
    print(f"{BOLD}{CYAN}  {msg}{RESET}")
    print(f"{BOLD}{CYAN}{'─'*60}{RESET}")


def check_python():
    """Verifica versión de Python."""
    header("1. Python")
    v = sys.version_info
    version_str = f"{v.major}.{v.minor}.{v.micro}"
    if v.major == 3 and v.minor >= 10:
        ok(f"Python {version_str}")
    elif v.major == 3 and v.minor >= 9:
        warn(f"Python {version_str} — funciona, pero se recomienda 3.10+")
    else:
        fail(f"Python {version_str} — se requiere Python 3.10+")
    return v.major == 3 and v.minor >= 10


def check_tensorflow():
    """Verifica TensorFlow y su versión."""
    header("2. TensorFlow")
    try:
        import tensorflow as tf
        version = tf.__version__
        ok(f"TensorFlow {version}")

        # Verificar si es GPU-compatible
        if hasattr(tf, 'sysconfig'):
            build_info = tf.sysconfig.get_build_info()
            cuda_version = build_info.get('cuda_version', 'N/A')
            cudnn_version = build_info.get('cudnn_version', 'N/A')
            ok(f"Compilado con CUDA: {cuda_version}")
            ok(f"Compilado con cuDNN: {cudnn_version}")

        return True, tf
    except ImportError:
        fail("TensorFlow NO instalado. Ejecuta: pip install tensorflow[and-cuda]")
        return False, None
    except Exception as e:
        fail(f"Error al importar TensorFlow: {e}")
        return False, None


def check_gpu(tf):
    """Verifica GPU(s) detectada(s)."""
    header("3. GPU NVIDIA")

    if tf is None:
        fail("TensorFlow no disponible — no se puede verificar GPU")
        return False

    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        ok(f"GPU(s) detectada(s): {len(gpus)}")
        for i, gpu in enumerate(gpus):
            details = tf.config.experimental.get_device_details(gpu)
            name = details.get('device_name', gpu.name)
            compute_cap = details.get('compute_capability', 'N/A')
            ok(f"  [{i}] {name} (Compute Capability: {compute_cap})")
    else:
        fail(
            "No se detectó GPU.\n"
            "    Posibles causas:\n"
            "    - CUDA/cuDNN no instalado o versión incompatible\n"
            "    - Driver NVIDIA desactualizado\n"
            "    - TensorFlow instalado sin soporte GPU (tensorflow-cpu)\n"
            "    Verifica con: nvidia-smi"
        )
        return False

    # VRAM
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total,memory.free,driver_version',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            for line in result.stdout.strip().split('\n'):
                parts = [p.strip() for p in line.split(',')]
                if len(parts) == 4:
                    name, total, free, driver = parts
                    ok(f"  {name}: {total} MB total, {free} MB libre")
                    ok(f"  Driver NVIDIA: {driver}")
    except Exception:
        warn("No se pudo obtener información de VRAM (nvidia-smi no disponible)")

    return True


def check_cuda_system():
    """Verifica CUDA del sistema."""
    header("4. CUDA / cuDNN del sistema")

    # CUDA
    cuda_home = os.environ.get('CUDA_HOME') or os.environ.get('CUDA_PATH')
    if cuda_home:
        ok(f"CUDA_HOME: {cuda_home}")
    else:
        warn("CUDA_HOME no está en las variables de entorno")

    # nvidia-smi
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=driver_version',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10
        )
        if result.returncode == 0:
            driver = result.stdout.strip()
            ok(f"nvidia-smi disponible (driver: {driver})")
        else:
            fail("nvidia-smi no funciona correctamente")
    except FileNotFoundError:
        fail("nvidia-smi no encontrado en PATH")
    except Exception as e:
        fail(f"Error al ejecutar nvidia-smi: {e}")


def check_dataset(config):
    """Verifica existencia del dataset."""
    header("5. Dataset")

    data_dir = Path(os.environ.get('DATA_DIR', config.get('data_dir', ''))).resolve()
    augmented_dir = Path(os.environ.get('AUGMENTED_DIR', config.get('augmented_dir', ''))).resolve()
    metadata_csv = Path(os.environ.get('METADATA_CSV', config.get('metadata_csv', ''))).resolve()

    if data_dir.exists():
        # Contar imágenes
        n_images = sum(1 for _ in data_dir.rglob('*.png'))
        if n_images > 0:
            ok(f"data_dir: {data_dir} ({n_images} imágenes)")
        else:
            fail(f"data_dir existe pero no contiene imágenes: {data_dir}")
    else:
        fail(
            f"data_dir NO encontrado: {data_dir}\n"
            f"    Coloca el dataset en esa ruta o ajusta 'data_dir' en\n"
            f"    config/training_config.yaml o la variable DATA_DIR"
        )

    if config.get('use_augmented', False):
        if augmented_dir.exists():
            n_aug = sum(1 for _ in augmented_dir.rglob('*.png'))
            ok(f"augmented_dir: {augmented_dir} ({n_aug} imágenes)")
        else:
            warn(f"augmented_dir NO encontrado: {augmented_dir} (use_augmented=true)")

    if metadata_csv.exists():
        ok(f"metadata_csv: {metadata_csv}")
    else:
        warn(f"metadata_csv NO encontrado: {metadata_csv}")


def check_output_dirs(config):
    """Verifica directorios de salida."""
    header("6. Directorios de salida")

    experiments_dir = Path(config.get('experiments_dir', 'experiments'))
    logs_dir = Path('logs')

    for d in [experiments_dir, logs_dir]:
        d.mkdir(parents=True, exist_ok=True)
        ok(f"{d.name}/: {d.resolve()}")


def check_dependencies():
    """Verifica dependencias de requirements.txt."""
    header("7. Dependencias")

    deps = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn',
        'yaml': 'PyYAML',
        'tensorboard': 'tensorboard',
    }

    all_ok = True
    for import_name, pkg_name in deps.items():
        try:
            mod = importlib.import_module(import_name)
            version = getattr(mod, '__version__', 'OK')
            ok(f"{pkg_name} ({version})")
        except ImportError:
            fail(f"{pkg_name} NO instalado")
            all_ok = False

    return all_ok


def main():
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  VERIFICACIÓN DEL ENTORNO DE ENTRENAMIENTO{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    # Cambiar al directorio training/
    training_dir = Path(__file__).resolve().parent.parent
    os.chdir(training_dir)
    print(f"  Directorio de trabajo: {training_dir}")

    # Cargar config
    config = {}
    config_path = training_dir / 'config' / 'training_config.yaml'
    if config_path.exists():
        try:
            import yaml
            with open(config_path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            ok(f"Config cargado: {config_path.name}")
        except Exception as e:
            warn(f"No se pudo cargar config: {e}")
    else:
        warn(f"Config no encontrado: {config_path}")

    # Ejecutar verificaciones
    py_ok = check_python()
    tf_ok, tf = check_tensorflow()
    gpu_ok = check_gpu(tf)
    check_cuda_system()
    check_dataset(config)
    check_output_dirs(config)
    deps_ok = check_dependencies()

    # Resumen
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}  RESUMEN{RESET}")
    print(f"{BOLD}{'='*60}{RESET}")

    all_critical = py_ok and tf_ok and gpu_ok
    if all_critical and deps_ok:
        print(f"\n  {GREEN}{BOLD}✓ Entorno listo para entrenar.{RESET}")
        print(f"\n  Siguiente paso:")
        print(f"    cd {training_dir}")
        print(f"    python train.py --architecture densenet121\n")
    elif all_critical:
        print(f"\n  {YELLOW}{BOLD}⚠ GPU detectada pero faltan algunas dependencias.{RESET}")
        print(f"    pip install -r requirements.txt\n")
    else:
        print(f"\n  {RED}{BOLD}✗ El entorno NO está listo para entrenar con GPU.{RESET}")
        print(f"    Revisa los errores anteriores.\n")

    sys.exit(0 if all_critical else 1)


if __name__ == '__main__':
    main()
