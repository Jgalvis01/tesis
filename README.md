# Tesis — Clasificación de Lesiones Cutáneas con Deep Learning

Clasificación automatizada de 7 tipos de lesiones cutáneas (incluyendo melanoma) usando redes neuronales convolucionales preentrenadas sobre el dataset HAM10000.

## Módulos

| Módulo | Descripción | Documentación |
|--------|-------------|---------------|
| [preprocessing/](preprocessing/) | Pipeline de preprocesamiento de imágenes (resize, denoise y CLAHE) | [README](preprocessing/README.md) |
| [training/](training/) | Entrenamiento, evaluación y exportación de modelos CNN | [README](training/README.md) |

## Documentación

| Archivo | Contenido |
|---------|-----------|
| [docs/arquitectura.md](docs/arquitectura.md) | Estructura del proyecto, patrones y decisiones técnicas |
| [docs/configuracion.md](docs/configuracion.md) | Dependencias, CUDA, variables de entorno |
| [docs/training.md](docs/training.md) | Flujos de entrenamiento, evaluación, exportación |
| [docs/01_preprocessing.md](docs/01_preprocessing.md) | Pipeline de preprocesamiento paso a paso |
| [docs/02_augmentation.md](docs/02_augmentation.md) | Estrategia de augmentación online y artefactos offline históricos |
| [docs/03_model_architecture_and_training.md](docs/03_model_architecture_and_training.md) | Arquitectura de modelos y flujo de transfer learning |
| [training/GUIA_FLUJO_ENTRENAMIENTO.md](training/GUIA_FLUJO_ENTRENAMIENTO.md) | Guía paso a paso para ejecutar el entrenamiento E1–E7 |

## Quick Start (entrenamiento con GPU NVIDIA)

```bash
cd tesis
python3 -m venv training/venv
source training/venv/bin/activate
python -m pip install "tensorflow[and-cuda]>=2.15.0"
python -m pip install -r training/requirements.txt
python -m pip install -r preprocessing/requirements.txt
cd training
python scripts/check_env.py
python train.py --architecture densenet121 --protocol grouped
```

Ver [training/README.md](training/README.md) para opciones completas.

## Estado de la ejecución validada

El 22 de octubre de 2026 se ejecutó el flujo sobre HAM10000:

- 10.015 imágenes originales procesadas sin errores.
- Splits agrupado y aleatorio generados con semilla 42.
- E1_B ejecutado con DenseNet121 y protocolo agrupado por `lesion_id`.
- GPU validada: NVIDIA RTX A4000 de 16 GB.
- TensorFlow 2.21.0, Keras 3.15.1 y mixed precision activos.
- Los tests de `training/tests/` pasaron: 4 tests.
- El resultado histórico de E1_B (accuracy 0.5947, Macro-F1 0.5149) queda
  marcado como evaluación con postprocesado no definido/umbral MEL aplicado;
  no es una medición argmax pura comparable. El diagnóstico v1.3 tampoco
  encontró una configuración que pase el gate en validation.

El resultado completo está en
`training/experiments/densenet121_20261022_170402/`. No se iniciaron E2–E7
porque la guía exige diagnosticar primero el fallo del gate.

La estrategia oficial dejó de consumir `data/augmented/`: el entrenamiento usa
las imágenes originales de `data/processed/` y aumenta online únicamente el
conjunto de entrenamiento.