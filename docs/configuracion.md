# Configuración del Proyecto

## Descripción
Documentación de dependencias, versiones, variables de entorno y configuración necesaria para ejecutar los módulos del proyecto.

## Elementos

### Python
- Versión requerida: 3.10+
- Versión validada en el laboratorio: 3.12.3

### TensorFlow
- Versión mínima declarada: 2.15.0
- Versión validada en el laboratorio: 2.21.0
- Formato de modelo: `.keras` (Keras 3)
- Ubicación: `training/requirements.txt`

### Compatibilidad CUDA / cuDNN

| TensorFlow | CUDA | cuDNN | Notas |
|------------|------|-------|-------|
| 2.15.x | 12.2 | 8.9 | Compatible con Python según la plataforma |
| 2.16.x | 12.3 | 8.9 | Keras 3 por defecto |
| 2.17.x | 12.3 | 9.1 | |
| 2.21.0 | 12.5.1 vía pip | 9 | Versión validada con Python 3.12 y RTX A4000 |

### Instalación de TensorFlow con GPU

#### Linux / WSL2 (recomendado)
```bash
pip install tensorflow[and-cuda]>=2.15.0
```
Esto instala CUDA y cuDNN automáticamente vía pip (no requiere instalación manual del sistema).
En el equipo validado, las bibliotecas instaladas por pip se agregan al
`LD_LIBRARY_PATH` desde `training/venv/bin/activate`; sin esa ruta TensorFlow
puede importar correctamente, pero no registrar la GPU.

#### Windows nativo
TensorFlow con CUDA **no es soportado oficialmente** en Windows nativo desde TF 2.11+. Opciones:
1. **WSL2 (recomendado):** Instalar Ubuntu en WSL2 y seguir instrucciones de Linux
2. **DirectML (GPU AMD/Intel/NVIDIA):** `pip install tensorflow-cpu==2.15.0 tensorflow-directml-plugin`

### Variables de entorno
Definidas en `training/.env.example`. Sobrescriben valores del YAML:

| Variable | Descripción | Ejemplo |
|----------|-------------|---------|
| `DATA_DIR` | Directorio de imágenes procesadas | `/data/ham10000/processed` |
| `AUGMENTED_DIR` | Directorio de imágenes aumentadas | `/data/ham10000/augmented` |
| `METADATA_CSV` | Ruta al CSV de metadata | `/data/ham10000/HAM10000_metadata.csv` |

### Archivos de configuración

| Archivo | Módulo | Contenido |
|---------|--------|-----------|
| `training/config/training_config.yaml` | training | Hiperparámetros, rutas, callbacks, hardware |
| `preprocessing/config/pipeline_config.yaml` | preprocessing | Etapas de preprocesamiento, augmentación |
| `training/.env.example` | training | Template de variables de entorno |

### Dependencias por módulo

#### training/requirements.txt
```
tensorflow>=2.15.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.2.0
matplotlib>=3.7.0
seaborn>=0.12.0
PyYAML>=6.0
tensorboard>=2.15.0
```

#### preprocessing/requirements.txt
```
numpy>=1.24.0
opencv-python>=4.7.0
pandas>=2.0.0
scikit-learn>=1.2.0
albumentations>=1.3.0
PyYAML>=6.0
joblib>=1.2.0
pytest>=7.0.0
```

## Flujos

### Instalación del entorno de entrenamiento (equipo con GPU)
1. Instalar driver NVIDIA compatible
2. Crear entorno virtual: `python -m venv venv && source venv/bin/activate`
3. Instalar dependencias: `pip install -r training/requirements.txt`
4. (Opcional) Copiar `.env.example` a `.env` y ajustar rutas
5. Verificar: `python training/scripts/check_env.py`

## Convenciones
- Configuración centralizada en YAML, overridable por CLI y variables de entorno
- Un `requirements.txt` por módulo (preprocessing, training)
- Versiones mínimas en requirements, no pinned exacto (para flexibilidad con CUDA)

## Historial de cambios
- 2026-10-22: Validado el entorno real con Python 3.12.3, TensorFlow 2.21.0, Keras 3.15.1, CUDA 12.5.1/cuDNN 9 vía pip y RTX A4000. Se documentó la carga persistente de bibliotecas CUDA desde el entorno virtual. Se retiró del Quick Start la suposición de que `python` global y CUDA del sistema bastan para registrar la GPU.
- 2026-10-21: La configuración usa split agrupado persistido, `use_augmented: false`, pesos `balanced_original` y monitorización `val_macro_f1`; se añadieron los protocolos de evaluación y TTA.
- 2026-09-29: Creado. Documentación de dependencias, CUDA, variables de entorno y configuración para migración a GPU NVIDIA local.
