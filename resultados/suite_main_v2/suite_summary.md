# Resultados de la Suite `main_v2` — Resumen de Validación (Fase D)

- **Fecha de generación:** 2026-11-03 23:25:36
- **Commit Git:** `f630e72dd376ede640ff0d9a5b6098cdc7630fba`
- **Protocolo:** `grouped` (`ham10000_grouped_seed42.csv`)
- **Corridas completadas:** `6 / 6`
- **Estado del conjunto de test:** **INTACTO (no evaluado en Fase D)**.

## 1. Métricas en Validación — Última Época (`argmax` puro, media ± std entre semillas)

| Arquitectura | Receta | Parámetros | s/época | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv3` | `pretrained_v2` | 3,244,167 | 23.3 ± 8.4 | 0.8400 ± 0.0021 | 0.7291 ± 0.0033 | 0.7286 ± 0.0053 | 0.5000 ± 0.0094 | 0.9006 ± 0.0005 | 0.9650 ± 0.0002 |
| `efficientnetv2s` | `pretrained_v2` | 20,661,095 | 29.6 ± 0.3 | 0.8389 ± 0.0017 | 0.7506 ± 0.0073 | 0.7474 ± 0.0029 | 0.5314 ± 0.0157 | 0.8883 ± 0.0034 | 0.9642 ± 0.0008 |
| `densenet121` | `pretrained_v2` | 7,301,703 | 29.4 ± 0.4 | 0.8284 ± 0.0003 | 0.7313 ± 0.0113 | 0.7269 ± 0.0080 | 0.5629 ± 0.0409 | 0.9058 ± 0.0023 | 0.9662 ± 0.0005 |

## 2. Métricas en Validación — Mejor Checkpoint (`argmax` puro + Gate, media ± std)

| Arquitectura | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | Sens. MEL (Pto. Op.) | AUC MEL | AUC Macro OvR | Gate (val) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `mobilenetv3` | 0.8386 ± 0.0119 | 0.7835 ± 0.0040 | 0.7551 ± 0.0005 | 0.5975 ± 0.0503 | 0.6635 ± 0.0094 | 0.9009 ± 0.0019 | 0.9664 ± 0.0001 | **PASS (2/2)** |
| `efficientnetv2s` | 0.8410 ± 0.0038 | 0.7660 ± 0.0149 | 0.7570 ± 0.0076 | 0.5692 ± 0.0283 | 0.6447 ± 0.0157 | 0.8954 ± 0.0034 | 0.9642 ± 0.0011 | **FAIL (1/2)** |
| `densenet121` | 0.8277 ± 0.0003 | 0.7437 ± 0.0107 | 0.7391 ± 0.0021 | 0.5660 ± 0.0126 | 0.6792 ± 0.0126 | 0.9028 ± 0.0017 | 0.9661 ± 0.0009 | **PASS (2/2)** |

## 3. Detalle por Semilla (`seed42`, `seed43`, `seed44`)

| Arquitectura | Seed | Últ. Acc | Últ. Bal Acc | Últ. Macro-F1 | Últ. MEL | Mejor Acc | Mejor Bal Acc | Mejor Macro-F1 | Mejor MEL | s/época | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `mobilenetv3` | 43 | 0.8379 | 0.7258 | 0.7233 | 0.4906 | 0.8267 | 0.7875 | 0.7556 | 0.6478 | 14.9 | PASS |
| `efficientnetv2s` | 43 | 0.8372 | 0.7579 | 0.7503 | 0.5472 | 0.8372 | 0.7808 | 0.7645 | 0.5975 | 29.9 | PASS |
| `densenet121` | 43 | 0.8281 | 0.7200 | 0.7189 | 0.5220 | 0.8281 | 0.7330 | 0.7370 | 0.5786 | 29.0 | PASS |
| `mobilenetv3` | 44 | 0.8421 | 0.7324 | 0.7339 | 0.5094 | 0.8505 | 0.7795 | 0.7545 | 0.5472 | 31.6 | PASS |
| `efficientnetv2s` | 44 | 0.8407 | 0.7433 | 0.7445 | 0.5157 | 0.8449 | 0.7511 | 0.7494 | 0.5409 | 29.2 | FAIL |
| `densenet121` | 44 | 0.8288 | 0.7426 | 0.7348 | 0.6038 | 0.8274 | 0.7543 | 0.7412 | 0.5535 | 29.8 | PASS |

## Historial de cambios
- **2026-11-03:** Generado reporte de validación de la suite `main_v2` (Fase D).
