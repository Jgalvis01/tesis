# Resultados de la Suite `paper_A_v1` — Resumen de Validación (Fase D)

- **Fecha de generación:** 2026-10-27 21:25:48
- **Commit Git:** `5efd64ff732b1b953ee1deba2c308983c7d06128`
- **Protocolo:** `random` (`ham10000_random_seed42.csv`)
- **Corridas completadas:** `6 / 6`
- **Estado del conjunto de test:** **INTACTO (no evaluado en Fase D)**.

## 1. Métricas en Validación — Última Época (`argmax` puro, media ± std entre semillas)

| Arquitectura | Receta | Parámetros | s/época | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `cnn_bilstm` | `scratch_v1` | 2,982,343 | 17.4 ± 0.2 | 0.7772 ± 0.0044 | 0.6142 ± 0.0303 | 0.6144 ± 0.0129 | 0.3513 ± 0.0231 | 0.8653 ± 0.0067 | 0.9404 ± 0.0031 |
| `densenet121` | `pretrained_v1` | 7,301,703 | 11.6 ± 0.4 | 0.8265 ± 0.0051 | 0.7458 ± 0.0035 | 0.7531 ± 0.0013 | 0.5848 ± 0.0157 | 0.9159 ± 0.0013 | 0.9708 ± 0.0005 |

## 2. Métricas en Validación — Mejor Checkpoint (`argmax` puro + Gate, media ± std)

| Arquitectura | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | Sens. MEL (Pto. Op.) | AUC MEL | AUC Macro OvR | Gate (val) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cnn_bilstm` | 0.7841 ± 0.0075 | 0.6550 ± 0.0075 | 0.6402 ± 0.0037 | 0.4291 ± 0.0172 | 0.6427 ± 0.1830 | 0.8721 ± 0.0078 | 0.9420 ± 0.0006 | **FAIL (0/3)** |
| `densenet121` | 0.8253 ± 0.0017 | 0.7599 ± 0.0137 | 0.7604 ± 0.0050 | 0.6128 ± 0.0416 | 0.6906 ± 0.0286 | 0.9156 ± 0.0009 | 0.9711 ± 0.0004 | **PASS (3/3)** |

## 3. Detalle por Semilla (`seed42`, `seed43`, `seed44`)

| Arquitectura | Seed | Últ. Acc | Últ. Bal Acc | Últ. Macro-F1 | Últ. MEL | Mejor Acc | Mejor Bal Acc | Mejor Macro-F1 | Mejor MEL | s/época | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `cnn_bilstm` | 42 | 0.7776 | 0.6428 | 0.6271 | 0.3832 | 0.7909 | 0.6476 | 0.6373 | 0.4072 | 17.2 | FAIL |
| `densenet121` | 42 | 0.8336 | 0.7495 | 0.7544 | 0.5928 | 0.8269 | 0.7793 | 0.7675 | 0.6647 | 12.2 | PASS |
| `cnn_bilstm` | 43 | 0.7716 | 0.6276 | 0.6193 | 0.3293 | 0.7876 | 0.6520 | 0.6455 | 0.4311 | 17.6 | FAIL |
| `densenet121` | 43 | 0.8242 | 0.7412 | 0.7513 | 0.5988 | 0.8262 | 0.7493 | 0.7565 | 0.6108 | 11.3 | PASS |
| `cnn_bilstm` | 44 | 0.7823 | 0.5723 | 0.5968 | 0.3413 | 0.7736 | 0.6653 | 0.6379 | 0.4491 | 17.5 | FAIL |
| `densenet121` | 44 | 0.8216 | 0.7467 | 0.7536 | 0.5629 | 0.8229 | 0.7512 | 0.7572 | 0.5629 | 11.3 | PASS |

## Historial de cambios
- **2026-10-27:** Generado reporte de validación de la suite `paper_A_v1` (Fase D).
