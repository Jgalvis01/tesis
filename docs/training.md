# Entrenamiento CNN — Clasificación de Melanoma (HAM10000)

## Descripción
Módulo de entrenamiento, evaluación, exportación y comparación de tres arquitecturas CNN preentrenadas (DenseNet121, ResNet50, MobileNetV3Large) para la clasificación de lesiones cutáneas. Usa transfer learning en dos fases sobre imágenes preprocesadas por el módulo `preprocessing/`.

Migrado desde Google Colab a entrenamiento local con GPU NVIDIA.

## Elementos

### train.py
- Ubicación: `training/train.py`
- Función: CLI principal de entrenamiento. Soporta entrenamiento completo, reanudación (`--resume`), evaluación (`--evaluate-only`) y comparación (`--compare`).
- Dependencias: `src/data/`, `src/models/`, `src/training/`, `src/evaluation/`, `src/utils/`
- Notas: Reemplaza a `scripts/run_training.py` como punto de entrada oficial.

### evaluate.py
- Ubicación: `training/evaluate.py`
- Función: Evaluación independiente de un modelo `.keras` sobre el set de test. Genera classification_report, confusion_matrix y resumen JSON.
- Dependencias: `src/data/dataset_loader.py`, `src/evaluation/metrics.py`

### export.py
- Ubicación: `training/export.py`
- Función: Exporta el mejor modelo a formatos de deployment: `.keras`, `.tflite`, `saved_model/`, `model_config.json`, `label_map.json`.
- Dependencias: TensorFlow

### src/data/dataset_loader.py
- Ubicación: `training/src/data/dataset_loader.py`
- Función: Carga splits persistidos por imagen o por `lesion_id`, usa solo originales de `processed/`, cachea imágenes y aplica aumento online y pesos por muestra.
- Dependencias: TensorFlow, pandas, sklearn (para class_folders), preprocessing/src/ (para modo preprocessing)

### src/models/
- Ubicación: `training/src/models/`
- Función: Builders de arquitecturas CNN. Cada builder expone `build()`, `get_preprocess_fn()`, `get_unfreeze_prefix()`.
- Notas: `model_registry.py` mapea nombre → builder.

### src/training/trainer.py
- Ubicación: `training/src/training/trainer.py`
- Función: Motor de entrenamiento en dos fases (cabezal congelado → fine-tuning). Incluye `train_phase2_only()` para reanudación.
- Dependencias: TensorFlow, `SparseClassRecall` (métrica custom)

### src/training/callbacks.py
- Ubicación: `training/src/training/callbacks.py`
- Función: Construcción de callbacks (EarlyStopping, ReduceLR, Checkpoint, CSVLogger, TensorBoard) + `save_run_config()` para reproducibilidad.

### src/utils/gpu.py
- Ubicación: `training/src/utils/gpu.py`
- Función: Detección de GPU NVIDIA, configuración de memory growth, mixed precision y estrategia multi-GPU.

### src/utils/seeds.py
- Ubicación: `training/src/utils/seeds.py`
- Función: Fijación de semillas (Python, NumPy, TensorFlow) para reproducibilidad.

### scripts/check_env.py
- Ubicación: `training/scripts/check_env.py`
- Función: Verificación del entorno (Python, TF, CUDA, GPU, VRAM, dataset, dependencias). Ejecutar en el equipo con GPU antes de entrenar.

### config/training_config.yaml
- Ubicación: `training/config/training_config.yaml`
- Función: Configuración centralizada de hiperparámetros, rutas, callbacks, hardware.
- Notas: Soporta override por variable de entorno (`DATA_DIR`, `AUGMENTED_DIR`, `METADATA_CSV`).

## Flujos

### Entrenamiento completo
```
python train.py [--architecture densenet121] [--batch-size 32] [--epochs 200]
```
1. Fija semillas → 2. Detecta GPU → 3. Carga datos → 4. Calcula class weights
5. Construye modelo → 6. Fase 1 (cabezal) → 7. Fase 2 (fine-tuning)
8. Evalúa sobre test → 9. Guarda reportes en experiments/

### Reanudación
```
python train.py --resume experiments/<run_id>
```
Detecta fase completada y continúa desde donde se interrumpió.

### Evaluación
```
python evaluate.py experiments/<run_id>/best_model.keras --architecture densenet121
```

### Exportación
```
python export.py experiments/<run_id>_phase2/best_model.keras
```
Genera: `.keras`, `.tflite`, `saved_model/`, `model_config.json`, `label_map.json`

### Comparación
```
python train.py --compare
```
Consolida resultados de todas las corridas en `experiments/comparison.csv`.

## Convenciones
- Modelo guardado como `.keras` (Keras 3 format)
- Experimentos en `experiments/<architecture>_<YYYYMMDD_HHMMSS>_phase{1,2}/`
- Config de cada corrida guardada en `experiments/<run_id>/run_config.json`
- Augmentación online en train (`tf.keras`/`tf.image`), sin consumir `data/augmented/`
- Normalización de backbone on-the-fly, no en disco
- Imágenes de entrada: PNG uint8 [0,255], 224×224×3

## Historial de cambios
- 2026-10-21: Cierre de pipeline para entrenamiento: split CSV obligatorio en ambos modos, augmentación antes de normalización, ABCD/scaler, focal loss, threshold MEL, gate de sanidad, hash de split, timer por época y ROI opcional. Aún se requieren las dependencias Python y el dataset para ejecutar las pruebas de runtime.
- 2026-10-21: Añadidos protocolos de split reproducibles (agrupado y aleatorio), pipeline original-only con pesos por muestra, métricas `val_macro_f1`, CNN-BiLSTM, fine-tuning completo salvo BatchNorm, evaluación con AUC/IC bootstrap/TTA y extracción ABCD/ROI.
- 2026-09-29: Migración de Google Colab a entrenamiento local GPU NVIDIA. Añadidos: `train.py`, `evaluate.py`, `export.py`, `check_env.py`, `src/utils/{gpu.py, seeds.py}`, `__init__.py` en todos los paquetes. DatasetLoader soporta modo `class_folders` y `preprocessing`. Trainer soporta `--resume`. Config guarda por corrida. Mixed precision y multi-GPU configurables. Requirements documentados con compatibilidad CUDA.
