# Tesis — Clasificación de Lesiones Cutáneas con Deep Learning (HAM10000)

Clasificación multiclase de 7 tipos de lesiones dermatoscópicas sobre el dataset HAM10000 empleando 5 arquitecturas (`densenet121`, `resnet50`, `mobilenetv3`, `densenet121_bilstm`, `cnn_bilstm`).

## Módulos

| Módulo | Descripción | Guía de comandos |
|---|---|---|
| [`preprocessing/`](preprocessing/README.md) | Ingesta, curación y preprocesamiento de imágenes (224×224, denoise, CLAHE) | [`preprocessing/README.md`](preprocessing/README.md) |
| [`training/`](training/README.md) | Entrenamiento, suite multi-semilla (`main_v1`), evaluación y exportación | [`training/README.md`](training/README.md) |

## Documentación Técnica (`docs/`)

| Documento | Contenido |
|---|---|
| [`docs/arquitectura.md`](docs/arquitectura.md) | Arquitectura extremo a extremo, contratos entre módulos y estructura |
| [`docs/configuracion.md`](docs/configuracion.md) | Entorno GPU, versiones validadas, variables de entorno y dependencias |
| [`docs/training.md`](docs/training.md) | Diseño del módulo de entrenamiento, callbacks, pérdidas y métricas |
| [`docs/guia_flujo_entrenamiento.md`](docs/guia_flujo_entrenamiento.md) | Guía operativa vigente para las Fases C, D y E (`run_suite.py`) |
| [`docs/01_preprocessing.md`](docs/01_preprocessing.md) | Fundamentos del pipeline de preprocesamiento |
| [`docs/02_augmentation.md`](docs/02_augmentation.md) | Estrategia de aumento de datos online en `tf.data` |
| [`docs/03_model_architecture_and_training.md`](docs/03_model_architecture_and_training.md) | Arquitecturas de modelos, recetas `pretrained_v1` y `scratch_v1` |
| [`docs/resultados/E1B_diagnostico.md`](docs/resultados/E1B_diagnostico.md) | Diagnóstico consolidado de `E1_B` (D1–D9) y ablación `r1`–`r6` |

## Inicio Rápido

```bash
# 1. Activar entorno virtual validado (Python 3.12, TF 2.21, CUDA 12.5)
source training/venv/bin/activate

# 2. Verificar entorno y preflight
cd training
python scripts/check_env.py
python scripts/preflight.py --experiment E1_B --skip-tests

# 3. Ejecutar pruebas unitarias y smoke test
pytest -m "not slow"
python scripts/smoke.py

# 4. Ejecutar suite experimental principal (3 semillas × 5 arquitecturas, solo validación)
python scripts/run_suite.py --suite main_v1 --dry-run
```
