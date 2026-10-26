# Configuración del Proyecto

## 1. Entorno Validado de Laboratorio
- **Hardware:** NVIDIA RTX A4000 (16 GB VRAM).
- **Sistema Operativo:** Linux.
- **Python:** `3.12.3` (`training/venv`).
- **TensorFlow / Keras:** `TensorFlow 2.21.0`, `Keras 3.15.1` con CUDA `12.5.1` y cuDNN `9` instalados en el entorno virtual.

## 2. Variables de Entorno (`training/.env.example`)
Permiten sobrescribir las rutas de datos sin modificar los archivos YAML:

| Variable | Descripción | Valor por defecto (relativo a `training/`) |
|---|---|---|
| `DATA_DIR` | Directorio de imágenes PNG preprocesadas | `../preprocessing/data/processed/ham10000` |
| `METADATA_CSV` | Ruta al CSV de metadata de HAM10000 | `../preprocessing/data/raw/ham10000/HAM10000_metadata.csv` |

## 3. Archivos de Configuración

| Ruta | Propósito |
|---|---|
| [`preprocessing/config/pipeline_config.yaml`](../preprocessing/config/pipeline_config.yaml) | Etapas de preprocesamiento (`resize`, `denoise`, `contrast`) |
| [`training/config/training_config.yaml`](../training/config/training_config.yaml) | Configuración base del módulo de entrenamiento |
| `training/config/recipes/pretrained_v1.yaml` | Receta oficial (`r3`) para arquitecturas preentrenadas en ImageNet |
| `training/config/recipes/scratch_v1.yaml` | Receta oficial para `cnn_bilstm` entrenado desde cero |
| `training/config/suites/main_v1.yaml` | Definición de la suite experimental (5 arquitecturas × semillas 42, 43, 44) |
| [`docs/resultados/E1B_configs/`](resultados/E1B_configs/) | Configuraciones históricas `r1`–`r6` del diagnóstico de `E1_B` |

## 4. Notas sobre el Diagnóstico `E1_B`
- El resultado histórico de test de `E1_B` (`accuracy=0.5947`, `MEL recall=0.8365`) se evaluó con `mel_threshold=0.17` y no es comparable con `argmax` puro; el punto de referencia de validación es `r3` (`pretrained_v1.yaml`).
- La configuración `r6` (muestreo balanceado) colapsó (`val balanced_acc=0.3357`) y se retiró del código activo.

## Historial de cambios
- **2026-10-26:** Añadidas las rutas de recetas (`pretrained_v1.yaml`, `scratch_v1.yaml`) y suites (`main_v1.yaml`), eliminadas las referencias activas a variables de aumento offline y documentadas las conclusiones de `E1_B` (`r3` adoptada, `r6` retirada).
- **2026-10-22:** Validado el entorno con Python 3.12.3, TensorFlow 2.21.0, Keras 3.15.1 y RTX A4000.
- **2026-10-21:** Añadida configuración de split agrupado persistido y monitoreo por `val_macro_f1`.
- **2026-09-29:** Creación del documento.
