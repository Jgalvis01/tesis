# Módulo de Entrenamiento, Suite y Evaluación (`training/`)

## 1. Descripción
Módulo encargado del entrenamiento reproducible, ejecución de la suite experimental multi-semilla (`main_v1`), auditoría de modelos y evaluación sobre el dataset HAM10000 para las 5 arquitecturas del proyecto (`densenet121`, `resnet50`, `mobilenetv3`, `densenet121_bilstm`, `cnn_bilstm`).

## 2. Componentes Principales

| Archivo | Responsabilidad |
|---|---|
| [`training/train.py`](../training/train.py) | CLI de entrenamiento individual, reanudación (`--resume`) y evaluación (`--evaluate-only`) |
| [`training/evaluate.py`](../training/evaluate.py) | Evaluación independiente de un checkpoint `.keras` (`argmax` puro por defecto; flags opcionales para `--mel-threshold`, `--tta`, `--prior-alpha`) |
| [`training/export.py`](../training/export.py) | Exportación a `.keras`, `saved_model/` y `.tflite` |
| `training/scripts/run_suite.py` | Runner secuencial reanudable para la suite `main_v1` (Fase D en validación y Fase E en test; `--phase-e --dry-run` sin escribir ni abrir test) |
| `training/scripts/verify_val_predictions.py` | Verificación previa al tag: re-predicción de val con la misma función que test (`predict_last_model_on_split`) |
| `training/scripts/report_phase_e.py` | Informe final de la Fase E a partir de los archivos guardados, sin nueva inferencia |
| `training/scripts/smoke.py` | Prueba de humo en GPU (2 épocas sobre 256 imágenes por arquitectura) |
| [`training/scripts/check_gate.py`](../training/scripts/check_gate.py) | Verificación individual de los 4 criterios del gate (`acc >= 0.80`, `bal_acc >= 0.65`, `macro_f1 >= 0.65`, `mel_recall >= 0.65`) |
| [`training/src/data/splits.py`](../training/src/data/splits.py) | Fuente única de generación y validación de splits (`grouped` y `random`) |
| [`training/src/data/dataset_loader.py`](../training/src/data/dataset_loader.py) | Pipeline `tf.data` leyendo exclusivamente `processed/`, con aumento online en `train` y pesos `sqrt_balanced` |
| [`training/src/data/class_weights.py`](../training/src/data/class_weights.py) | Modos `balanced_original`, `sqrt_balanced` y `none` |
| [`training/src/training/trainer.py`](../training/src/training/trainer.py) | Entrenamiento en 2 fases (`pretrained_v1`) o 1 fase (`scratch_v1`), descongelado `all_except_bn` |
| [`training/src/training/callbacks.py`](../training/src/training/callbacks.py) | `ValMacroMetrics`, `DelayedEarlyStopping`, `cosine_warmup` y `save_run_config` |
| [`training/src/training/loss_functions.py`](../training/src/training/loss_functions.py) | `SparseCategoricalCrossentropy` (Focal Loss archivada en [`archive/focal_loss.py`](../archive/focal_loss.py)) |
| [`training/src/evaluation/metrics.py`](../training/src/evaluation/metrics.py) | Cálculo de métricas, AUC macro/MEL, especificidad por clase, IC 95% bootstrap, guardado de `*_probs.npy` y `*_labels.npy` |

## 3. Referencia de Validación (`E1_B` y Receta `r3`)

- Las métricas históricas de test de `E1_B` (`accuracy=0.5947`, `balanced_acc=0.5742`, `Macro-F1=0.5149`, `MEL recall=0.8365`) se calcularon con `mel_threshold=0.17` activado automáticamente por `train.py` y **no son comparables con `argmax` puro**.
- Con `argmax` puro en validación, el checkpoint original de `E1_B` obtuvo `accuracy=0.7058`, `balanced_acc=0.7072` y `Macro-F1=0.6186`.
- Tras reemplazar `ReduceLROnPlateau` por `cosine_warmup` en Fase 2, adoptar pesos `sqrt_balanced` y subir a `batch_size=64` con `lr=3e-4` en Fase 1, la corrida **r3** alcanzó en validación `accuracy=0.8064`, `balanced_acc=0.6869` y `Macro-F1=0.6854` (última época), constituyendo el punto de referencia oficial (`pretrained_v1.yaml`).
- La corrida `r6` (muestreo balanceado) colapsó (`val accuracy=0.6765`, `val balanced_acc=0.3357`, `val Macro-F1=0.2873`) y fue retirada del código activo.
- El detalle completo se encuentra en [`resultados/E1B_diagnostico.md`](resultados/E1B_diagnostico.md).

## 4. Estado Final (Fase E cerrada)

- **Congelado:** tag `suite-main-v1-frozen` → commit `9fd4561`. La evaluación única de test se ejecutó el 2026-10-27 (`phase_e/TEST_DONE.json`); no se reevalúa test, no se reentrena y no se cambian umbrales.
- **Modelo final de la tesis: ENS-9** (`densenet121`, `mobilenetv3`, `densenet121_bilstm` × semillas 42/43/44, `last_model.keras`, sin TTA), con umbral MEL `t = 0.20` fijado en val (intervalo `[0.12, 0.27]`).
- **Test (protocolo B, N = 1,431):** accuracy `0.8022`, balanced accuracy `0.6127`, Macro-F1 `0.6484`, Weighted-F1 `0.8069`, sensibilidad MEL `0.7044`, especificidad MEL `0.8970`, AUC MEL `0.9166`. **Gate en test no alcanzado (2/4):** fallan balanced accuracy y Macro-F1.
- Informe completo, IC 95%, resultados por clase, candidatos secundarios, comparación con el paper y limitaciones: [`resultados/fase_e_test.md`](resultados/fase_e_test.md). Artefactos versionados en [`resultados/fase_e/`](resultados/fase_e/).

## Historial de cambios
- **2026-10-27:** Cierre de la Fase E: añadidos `verify_val_predictions.py` y `report_phase_e.py`, y la sección de estado final con el resultado único de test de ENS-9 (gate no alcanzado: 2/4).
- **2026-10-26:** Actualizado el diseño del módulo para incluir las 5 arquitecturas, `run_suite.py`, `smoke.py`, las recetas `pretrained_v1` (r3) y `scratch_v1`, la evaluación por defecto con `argmax` puro y el retiro de Focal Loss y del muestreo balanceado (`r6`). Documentado que el resultado histórico de test de `E1_B` usó `mel_threshold=0.17`.
- **2026-10-22:** Documentado el diagnóstico E1_B y la adenda v1.3.
- **2026-10-21:** Cierre del pipeline reproducible con splits CSV y métricas macro.
- **2026-09-29:** Migración inicial a entrenamiento local con GPU NVIDIA.
