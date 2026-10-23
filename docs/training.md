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

## Ejecución validada del proyecto

El 22 de octubre de 2026 se completó el primer entrenamiento oficial E1_B con
DenseNet121 y el split agrupado por `lesion_id`:

| Elemento | Resultado |
|---|---|
| Imágenes procesadas | 10.015, sin errores |
| Split | `ham10000_grouped_seed42.csv` |
| Conteos | train 7.153, val 1.431, test 1.431 |
| Hash del split | `6fe64fac8a2a80c1` |
| Hardware | NVIDIA RTX A4000, 16 GB |
| Entorno | Python 3.12.3, TensorFlow 2.21.0, Keras 3.15.1 |
| Tests CPU | 4 passed |
| Accuracy de test histórica* | 0.5947 |
| Balanced accuracy | 0.5742 |
| Macro-F1 | 0.5149 |
| Sensibilidad MEL histórica* | 0.8365 |
| Gate | FAIL: accuracy y Macro-F1 bajo el umbral |

*La primera evaluación aplicó un umbral MEL optimizado sobre validation y no
registró de forma completa la ruta/postprocesado; estos valores son históricos
y no comparables con argmax puro. La adenda v1.3 ejecutó r1–r6 solo en
validation y ninguna pasó el gate, por lo que no se repitió test.*

Los artefactos están en
`training/experiments/densenet121_20261022_170402/`. E1_B produjo checkpoints
de fase 1 y fase 2, reportes JSON, matriz de confusión y logs. E2–E7 no se
iniciaron porque el gate debe diagnosticarse antes de continuar.

Durante la ejecución se corrigieron tres problemas:

1. El `DatasetLoader` importaba el `src` de `training` en lugar de los módulos
   de `preprocessing`; ahora usa imports explícitos `preprocessing.src.*`.
2. `ReduceLROnPlateau` no recibía el `mode` del YAML; ahora respeta
   `mode: max` para `val_macro_f1`.
3. `check_gate.py` referenciaba una variable no definida; ahora evalúa cada
   métrica contra su umbral y reporta los fallos.

Además, se ajustaron los datos de la prueba de pesos de clase para que las
frecuencias de las clases realmente fueran diferentes. No se modificó la
lógica de `class_weights.py`.

## Historial de cambios

- 2026-10-22: Documentada la preparación de HAM10000 desde el archivo local de Kaggle, el preprocesamiento completo, los splits, la validación GPU, E1_B y sus métricas. Agregadas las correcciones de imports, callback y gate. Retirado el supuesto de que E1_B estaba aprobado: el resultado medido no supera el gate y E2–E7 quedan bloqueados.
- 2026-10-22: Adenda v1.3: D7–D9, D8 aprobado con accuracy 1.0 en 256 imágenes, r1–r6 ejecutadas solo en validation y corrección del registro de checkpoint/postprocesado. Ninguna corrida pasó el gate; E2–E7 siguen bloqueados.
- 2026-10-21: Cierre de pipeline para entrenamiento: split CSV obligatorio en ambos modos, augmentación antes de normalización, ABCD/scaler, focal loss, threshold MEL, gate de sanidad, hash de split, timer por época y ROI opcional. Aún se requieren las dependencias Python y el dataset para ejecutar las pruebas de runtime.
- 2026-10-21: Añadidos protocolos de split reproducibles (agrupado y aleatorio), pipeline original-only con pesos por muestra, métricas `val_macro_f1`, CNN-BiLSTM, fine-tuning completo salvo BatchNorm, evaluación con AUC/IC bootstrap/TTA y extracción ABCD/ROI.
- 2026-09-29: Migración de Google Colab a entrenamiento local GPU NVIDIA. Añadidos: `train.py`, `evaluate.py`, `export.py`, `check_env.py`, `src/utils/{gpu.py, seeds.py}`, `__init__.py` en todos los paquetes. DatasetLoader soporta modo `class_folders` y `preprocessing`. Trainer soporta `--resume`. Config guarda por corrida. Mixed precision y multi-GPU configurables. Requirements documentados con compatibilidad CUDA.
