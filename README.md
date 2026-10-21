# Tesis — Clasificación de Lesiones Cutáneas con Deep Learning

Clasificación automatizada de 7 tipos de lesiones cutáneas (incluyendo melanoma) usando redes neuronales convolucionales preentrenadas sobre el dataset HAM10000.

## Módulos

| Módulo | Descripción | Documentación |
|--------|-------------|---------------|
| [preprocessing/](preprocessing/) | Pipeline de preprocesamiento de imágenes (resize, denoise, CLAHE, augmentación offline) | [README](preprocessing/README.md) |
| [training/](training/) | Entrenamiento, evaluación y exportación de modelos CNN | [README](training/README.md) |

## Documentación

| Archivo | Contenido |
|---------|-----------|
| [docs/arquitectura.md](docs/arquitectura.md) | Estructura del proyecto, patrones y decisiones técnicas |
| [docs/configuracion.md](docs/configuracion.md) | Dependencias, CUDA, variables de entorno |
| [docs/training.md](docs/training.md) | Flujos de entrenamiento, evaluación, exportación |
| [docs/01_preprocessing.md](docs/01_preprocessing.md) | Pipeline de preprocesamiento paso a paso |
| [docs/02_augmentation.md](docs/02_augmentation.md) | Estrategia de augmentación dual (offline + online) |
| [docs/03_model_architecture_and_training.md](docs/03_model_architecture_and_training.md) | Arquitectura de modelos y flujo de transfer learning |
| [training/GUIA_FLUJO_ENTRENAMIENTO.md](training/GUIA_FLUJO_ENTRENAMIENTO.md) | Guía paso a paso para ejecutar el entrenamiento E1–E7 |

## Quick Start (entrenamiento con GPU NVIDIA)

```bash
cd training
python -m venv venv && source venv/bin/activate
pip install tensorflow[and-cuda]>=2.15.0
pip install -r requirements.txt
python scripts/check_env.py   # Verificar entorno
python train.py               # Entrenar DenseNet121
```

Ver [training/README.md](training/README.md) para opciones completas.