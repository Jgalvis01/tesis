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
| `training/scripts/phase_e2.py` | Fase E2 (Adenda v7.0): preregistro solo en val (selección del mejor modelo individual a 384 px, semilla desplegable, temperatura y 3 puntos de operación) y evaluación única en test con guardas (`--dry-run`, `--preregister`, `--test`) |
| `training/scripts/report_phase_e2.py` | Informe `fase_e2_test.md` y curva ROC de MEL a partir de los archivos guardados de la Fase E2, sin nueva inferencia |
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

## 5. Estado Final (Fase E2 cerrada — modelo individual a 384 px)

- **Segundo y último uso del test B.** Preregistro fijado solo en val y congelado en el tag `suite-main-v2-frozen` → commit `28aec4d`; evaluación única en test el 2026-11-04 (`suite_main_v2/phase_e2/TEST_DONE.json`). No se reevalúa test ni se reentrena.
- **Selección (val, regla de la Adenda v7.0 §2.2):** δ = 0.0112; empatan EfficientNetV2-S (Macro-F1 0.7477 ± 0.0030) y MobileNetV3 (0.7379 ± 0.0170); gana **MobileNetV3** por AUC MEL (0.9006 frente a 0.8856). Con Macro-F1 puro habría ganado EfficientNetV2-S; con margen fijo 0.02, MobileNetV3.
- **Modelo desplegable:** `mobilenetv3/seed44` (semilla de Macro-F1 mediano), `pretrained_v2`, 384 px, `last_model.keras`, sin TTA, T = 3.2933. Umbrales MEL: equilibrado `t = 0.20`, alta sensibilidad `t = 0.11`, Youden `t = 0.114`.
- **Test (N = 1,431), `argmax`:** accuracy `0.8176`, balanced accuracy `0.6172`, Macro-F1 `0.6473` (IC 95% [0.5852, 0.6953]), sensibilidad MEL `0.5094`, AUC MEL `0.9027`. En `t = 0.20`: sensibilidad MEL `0.7233`, especificidad `0.8962`, accuracy `0.7987`. **Gate en test no alcanzado (1/4 en los cuatro modos).**
- Media de las 3 semillas de MobileNetV3 a 384 px en test: Macro-F1 `0.6575 ± 0.0088`, frente a `0.4917–0.6318` de los individuales a 224 px de `main_v1`.
- Informe completo: [`resultados/fase_e2_test.md`](resultados/fase_e2_test.md); artefactos en [`resultados/fase_e2/`](resultados/fase_e2/).

## Historial de cambios
- **2026-11-04:** Cierre de la Fase E2 (Adenda v7.0): añadidos `phase_e2.py` y `report_phase_e2.py` y la sección 5 con la selección del mejor modelo individual a 384 px (MobileNetV3, desplegable `seed44`) y su evaluación única en test (segundo uso del test B; gate no alcanzado: 1/4).
- **2026-10-27:** Cierre de la Fase E: añadidos `verify_val_predictions.py` y `report_phase_e.py`, y la sección de estado final con el resultado único de test de ENS-9 (gate no alcanzado: 2/4).
- **2026-10-26:** Actualizado el diseño del módulo para incluir las 5 arquitecturas, `run_suite.py`, `smoke.py`, las recetas `pretrained_v1` (r3) y `scratch_v1`, la evaluación por defecto con `argmax` puro y el retiro de Focal Loss y del muestreo balanceado (`r6`). Documentado que el resultado histórico de test de `E1_B` usó `mel_threshold=0.17`.
- **2026-10-22:** Documentado el diagnóstico E1_B y la adenda v1.3.
- **2026-10-21:** Cierre del pipeline reproducible con splits CSV y métricas macro.
- **2026-09-29:** Migración inicial a entrenamiento local con GPU NVIDIA.
