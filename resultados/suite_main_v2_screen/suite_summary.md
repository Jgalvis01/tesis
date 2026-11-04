# Resultados de la Suite `main_v2_screen` — Resumen de Validación (Fase D)

- **Fecha de generación:** 2026-11-03 20:38:52
- **Commit Git:** `7c663138b042c144574382f1a0e3085fa67dbf9b`
- **Protocolo:** `grouped` (`ham10000_grouped_seed42.csv`)
- **Corridas completadas:** `4 / 4`
- **Estado del conjunto de test:** **INTACTO (no evaluado en Fase D)**.

## 1. Métricas en Validación — Última Época (`argmax` puro, media ± std entre semillas)

| Arquitectura | Receta | Parámetros | s/época | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | `pretrained_v2` | 7,301,703 | 35.3 ± 0.0 | 0.8344 ± 0.0000 | 0.7261 ± 0.0000 | 0.7333 ± 0.0000 | 0.5535 ± 0.0000 | 0.9050 ± 0.0000 | 0.9653 ± 0.0000 |
| `mobilenetv3` | `pretrained_v2` | 3,244,167 | 28.3 ± 0.0 | 0.8484 ± 0.0000 | 0.7537 ± 0.0000 | 0.7565 ± 0.0000 | 0.4780 ± 0.0000 | 0.9008 ± 0.0000 | 0.9661 ± 0.0000 |
| `efficientnetv2s` | `pretrained_v2` | 20,661,095 | 34.7 ± 0.0 | 0.8463 ± 0.0000 | 0.7491 ± 0.0000 | 0.7485 ± 0.0000 | 0.4906 ± 0.0000 | 0.8804 ± 0.0000 | 0.9615 ± 0.0000 |
| `convnext_tiny` | `pretrained_v2` | 28,018,791 | 37.0 ± 0.0 | 0.8239 ± 0.0000 | 0.7436 ± 0.0000 | 0.7289 ± 0.0000 | 0.4843 ± 0.0000 | 0.8985 ± 0.0000 | 0.9664 ± 0.0000 |

## 2. Métricas en Validación — Mejor Checkpoint (`argmax` puro + Gate, media ± std)

| Arquitectura | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | Sens. MEL (Pto. Op.) | AUC MEL | AUC Macro OvR | Gate (val) |
|---|---:|---:|---:|---:|---:|---:|---:|:---:|
| `densenet121` | 0.8302 ± 0.0000 | 0.7446 ± 0.0000 | 0.7397 ± 0.0000 | 0.6101 ± 0.0000 | 0.6541 ± 0.0000 | 0.8972 ± 0.0000 | 0.9643 ± 0.0000 | **PASS (1/1)** |
| `mobilenetv3` | 0.8519 ± 0.0000 | 0.7507 ± 0.0000 | 0.7701 ± 0.0000 | 0.5786 ± 0.0000 | 0.6541 ± 0.0000 | 0.9061 ± 0.0000 | 0.9687 ± 0.0000 | **PASS (1/1)** |
| `efficientnetv2s` | 0.8421 ± 0.0000 | 0.7532 ± 0.0000 | 0.7583 ± 0.0000 | 0.6226 ± 0.0000 | 0.6667 ± 0.0000 | 0.8984 ± 0.0000 | 0.9677 ± 0.0000 | **PASS (1/1)** |
| `convnext_tiny` | 0.8344 ± 0.0000 | 0.7616 ± 0.0000 | 0.7558 ± 0.0000 | 0.5346 ± 0.0000 | 0.6541 ± 0.0000 | 0.8971 ± 0.0000 | 0.9658 ± 0.0000 | **PASS (1/1)** |

## 3. Detalle por Semilla (`seed42`, `seed43`, `seed44`)

| Arquitectura | Seed | Últ. Acc | Últ. Bal Acc | Últ. Macro-F1 | Últ. MEL | Mejor Acc | Mejor Bal Acc | Mejor Macro-F1 | Mejor MEL | s/época | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `densenet121` | 42 | 0.8344 | 0.7261 | 0.7333 | 0.5535 | 0.8302 | 0.7446 | 0.7397 | 0.6101 | 35.3 | PASS |
| `mobilenetv3` | 42 | 0.8484 | 0.7537 | 0.7565 | 0.4780 | 0.8519 | 0.7507 | 0.7701 | 0.5786 | 28.3 | PASS |
| `efficientnetv2s` | 42 | 0.8463 | 0.7491 | 0.7485 | 0.4906 | 0.8421 | 0.7532 | 0.7583 | 0.6226 | 34.7 | PASS |
| `convnext_tiny` | 42 | 0.8239 | 0.7436 | 0.7289 | 0.4843 | 0.8344 | 0.7616 | 0.7558 | 0.5346 | 37.0 | PASS |

## Historial de cambios
- **2026-11-03:** Generado reporte de validación de la suite `main_v2_screen` (Fase D).
