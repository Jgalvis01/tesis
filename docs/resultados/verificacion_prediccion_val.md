# Verificación de Re-predicción en Validación (`suite_main_v1`) — Adenda v3.3 / v3.4

- **Fecha de generación:** 2026-10-27 17:43:48
- **Commit Git:** `a22b5d1aa2b979724affb7a353b93600f66850ea` (árbol de trabajo limpio)
- **Procedimiento:** `last_model.keras` recargado y predicho sobre val con `DatasetLoader` y el `preprocess_fn` actuales, sin TTA, mediante `run_suite.predict_last_model_on_split` (la misma función que la Fase E usa sobre test); comparación contra `val_last_probs.npy` y `DONE.json` (`val_last_epoch`).
- **Criterio vigente (Adenda v3.4):** `argmax` igual en `>= 1,428 / 1,431`; `|ΔMacro-F1| <= 0.001`; `len(val_labels) = 1,431` y mismo orden que `val_labels.npy`. El Δmax de probabilidad y la accuracy son informativos.
- **Criterio original (Adenda v3.3, sustituido):** además exigía `Δmax < 1e-3` y Macro-F1/accuracy iguales a 3 decimales; resultó inalcanzable con inferencia en `mixed_float16` (ver nota).
- **Estado del conjunto de test:** **INTACTO (0 lecturas de test)**.
- **Resultado:** **15 / 15 corridas superan todos los criterios.**

| Corrida | N val | Etiquetas (orden) | `argmax` coincidente | Macro-F1 guardado | Macro-F1 recalculado | ΔMacro-F1 | Δmax prob. (info) | Accuracy guardada → recalculada (info) | Resultado |
|---|---:|:---:|---:|---:|---:|---:|---:|---:|:---:|
| `densenet121/seed42` | 1,431 | OK | 1,431 / 1,431 | 0.7048 | 0.7048 | +0.0000 | 1.54e-03 | 0.8134 → 0.8134 | **PASS** |
| `resnet50/seed42` | 1,431 | OK | 1,431 / 1,431 | 0.6592 | 0.6592 | +0.0000 | 3.59e-03 | 0.8141 → 0.8141 | **PASS** |
| `mobilenetv3/seed42` | 1,431 | OK | 1,431 / 1,431 | 0.6884 | 0.6884 | +0.0000 | 9.75e-03 | 0.8113 → 0.8113 | **PASS** |
| `densenet121_bilstm/seed42` | 1,431 | OK | 1,431 / 1,431 | 0.6727 | 0.6727 | +0.0000 | 1.98e-03 | 0.8169 → 0.8169 | **PASS** |
| `cnn_bilstm/seed42` | 1,431 | OK | 1,431 / 1,431 | 0.5546 | 0.5546 | +0.0000 | 1.07e-03 | 0.7268 → 0.7268 | **PASS** |
| `densenet121/seed43` | 1,431 | OK | 1,431 / 1,431 | 0.6950 | 0.6950 | +0.0000 | 2.18e-03 | 0.8085 → 0.8085 | **PASS** |
| `resnet50/seed43` | 1,431 | OK | 1,431 / 1,431 | 0.6557 | 0.6557 | +0.0000 | 3.49e-03 | 0.8113 → 0.8113 | **PASS** |
| `mobilenetv3/seed43` | 1,431 | OK | 1,430 / 1,431 | 0.7169 | 0.7162 | -0.0006 | 7.13e-03 | 0.8218 → 0.8211 | **PASS** |
| `densenet121_bilstm/seed43` | 1,431 | OK | 1,431 / 1,431 | 0.6966 | 0.6966 | +0.0000 | 2.82e-03 | 0.8134 → 0.8134 | **PASS** |
| `cnn_bilstm/seed43` | 1,431 | OK | 1,431 / 1,431 | 0.5528 | 0.5528 | +0.0000 | 1.26e-03 | 0.7435 → 0.7435 | **PASS** |
| `densenet121/seed44` | 1,431 | OK | 1,431 / 1,431 | 0.6854 | 0.6854 | +0.0000 | 2.43e-03 | 0.8001 → 0.8001 | **PASS** |
| `resnet50/seed44` | 1,431 | OK | 1,431 / 1,431 | 0.6774 | 0.6774 | +0.0000 | 5.14e-03 | 0.8029 → 0.8029 | **PASS** |
| `mobilenetv3/seed44` | 1,431 | OK | 1,430 / 1,431 | 0.6863 | 0.6859 | -0.0004 | 9.01e-03 | 0.8197 → 0.8190 | **PASS** |
| `densenet121_bilstm/seed44` | 1,431 | OK | 1,431 / 1,431 | 0.6834 | 0.6834 | +0.0000 | 2.43e-03 | 0.8127 → 0.8127 | **PASS** |
| `cnn_bilstm/seed44` | 1,431 | OK | 1,431 / 1,431 | 0.5856 | 0.5856 | +0.0000 | 1.33e-03 | 0.7512 → 0.7512 | **PASS** |

## Doble predicción consecutiva (código actual)

`mobilenetv3/seed44` predicho dos veces seguidas con `predict_last_model_on_split` en el mismo proceso: **Δmax = 0.00e+00**, `argmax` coincidente en 1,431 / 1,431.

## Nota sobre float16

Los checkpoints usan `mixed_float16` en todas las capas salvo la `Dense` de salida (`float32`); p. ej., 430 capas en `densenet121/seed42`. La inferencia en GPU usa cuDNN con autoajuste de algoritmos, cuya selección puede variar entre procesos; con la precisión de float16 (~1e-3 relativo por operación) las probabilidades difieren en el orden de 1e-3 a 1e-2 (Δmax observado en esta tabla: 1.07e-03 a 9.75e-03) sin cambiar decisiones salvo casos frontera aislados. En el diagnóstico del 2026-10-27 sobre `mobilenetv3/seed44`: dos predicciones en procesos distintos con el mismo código difirieron en `Δmax = 1.13e-2` (1,431/1,431 `argmax` iguales); dentro de un mismo proceso, `Δmax = 0`; con `TF_DETERMINISTIC_OPS=1` y semilla fija, `Δmax = 0` también entre procesos; frente a la misma red en `float32`, `Δmax = 6.2e-2` (1,429/1,431). Por ello el Δmax no puede exigirse por debajo de 1e-3 y queda como dato informativo; el criterio se fija sobre decisiones (`argmax`) y Macro-F1. La Fase E calcula el umbral con val re-predicho por la misma función que test (`phase_e/val_repredicted/`).

## Historial de cambios
- **2026-10-27:** Primera verificación (Adenda v3.3, punto 2) con criterio `Δmax < 1e-3`: 0/15 PASS por ruido de float16 (etiquetas OK en 15/15; `argmax` >= 1,430/1,431 en 15/15).
- **2026-10-27:** Re-verificación con el criterio corregido de la Adenda v3.4 y el código final: 15/15 PASS.
