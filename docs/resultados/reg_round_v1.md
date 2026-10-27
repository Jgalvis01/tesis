# Ronda de Regularización en Validación (`mobilenetv3`) — Adenda v3.1 (Parte 1)

- **Fecha de generación:** 2026-10-27 17:02:38
- **Commit Git:** `e341a17`
- **Arquitectura evaluada:** `mobilenetv3` (`MobileNetV3Large`, `3,244,167` parámetros, 3 semillas: `42, 43, 44`)
- **Split:** `ham10000_grouped_seed42.csv` (validación agrupada por `lesion_id`, `N_val = 1,431`)
- **Época de referencia:** **Última época** (`val_last_probs.npy` / `last_model.keras`)
- **Subconjunto para brecha Train–Val:** Mismas `1,500` imágenes de `train` sin aumento (`seed=42`) empleadas en Fase D2.
- **Estado del conjunto de test:** **INTACTO (0 lecturas de test)**.

---

## 1. Resumen Comparativo en Validación — Última Época (Media ± Std entre 3 Semillas)

| Receta | Accuracy | Balanced Acc | Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR | Train-1500 Macro-F1 | Brecha Train–Val (Macro-F1) | Train-1500 Bal. Acc | Brecha Train–Val (Bal. Acc) | Épocas | s/época | Tiempo/corrida (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_v1` *(Referencia)* | 0.8176 ± 0.0045 | 0.7146 ± 0.0123 | **0.6972 ± 0.0140** | 0.5073 ± 0.0243 | 0.8890 ± 0.0022 | 0.9542 ± 0.0005 | 0.9397 ± 0.0045 | `+0.2425 ± 0.0153` | 0.9546 ± 0.0025 | `+0.2401 ± 0.0105` | 55.0 | 6.3 ± 0.5 | 5.78 |
| `pretrained_v1_ls` | 0.8127 ± 0.0010 | 0.6995 ± 0.0094 | **0.6796 ± 0.0055** | 0.5010 ± 0.0107 | 0.8774 ± 0.0014 | 0.9457 ± 0.0024 | 0.9336 ± 0.0097 | `+0.2541 ± 0.0081` | 0.9467 ± 0.0035 | `+0.2472 ± 0.0082` | 54.3 | 6.5 ± 0.6 | 5.85 |
| `pretrained_v1_aug` | 0.8029 ± 0.0026 | 0.6469 ± 0.0079 | **0.6246 ± 0.0145** | 0.4528 ± 0.0286 | 0.8858 ± 0.0032 | 0.9535 ± 0.0021 | 0.8016 ± 0.0239 | `+0.1771 ± 0.0124` | 0.8185 ± 0.0212 | `+0.1717 ± 0.0142` | 55.0 | 6.5 ± 0.1 | 5.97 |

---

## 2. Comparación Emparejada por Semilla (`seed42`, `seed43`, `seed44` — Última Época)

| Receta | Semilla | Accuracy | Balanced Acc | Macro-F1 | Δ Macro-F1 vs Ref | Sens. MEL | AUC MEL | Δ AUC MEL vs Ref | AUC Macro | Train-1500 F1 | Brecha Train–Val F1 | Train-1500 Bal Acc | Brecha Train–Val Bal Acc | Épocas | s/época | Tiempo (min) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `pretrained_v1` | 42 | 0.8113 | 0.7145 | **0.6884** | — | 0.4969 | 0.8920 | — | 0.9547 | 0.9457 | `+0.2573` | 0.9569 | `+0.2424` | 55 | 7.1 | 6.47 |
| `pretrained_v1` | 43 | 0.8218 | 0.7297 | **0.7169** | — | 0.4843 | 0.8870 | — | 0.9536 | 0.9384 | `+0.2215` | 0.9558 | `+0.2262` | 55 | 6.0 | 5.47 |
| `pretrained_v1` | 44 | 0.8197 | 0.6995 | **0.6863** | — | 0.5409 | 0.8879 | — | 0.9542 | 0.9350 | `+0.2488` | 0.9511 | `+0.2516` | 55 | 5.9 | 5.40 |
| `pretrained_v1_ls` | 42 | 0.8134 | 0.6920 | **0.6768** | `-0.0116` | 0.4969 | 0.8792 | `-0.0128` | 0.9491 | 0.9416 | `+0.2648` | 0.9487 | `+0.2567` | 55 | 7.3 | 6.65 |
| `pretrained_v1_ls` | 43 | 0.8113 | 0.7128 | **0.6872** | `-0.0297` | 0.4906 | 0.8759 | `-0.0111` | 0.9438 | 0.9393 | `+0.2522` | 0.9495 | `+0.2368` | 53 | 6.0 | 5.33 |
| `pretrained_v1_ls` | 44 | 0.8134 | 0.6937 | **0.6747** | `-0.0116` | 0.5157 | 0.8771 | `-0.0108` | 0.9443 | 0.9199 | `+0.2453` | 0.9418 | `+0.2481` | 55 | 6.1 | 5.57 |
| `pretrained_v1_aug` | 42 | 0.8022 | 0.6364 | **0.6065** | `-0.0819` | 0.4151 | 0.8820 | `-0.0100` | 0.9513 | 0.7679 | `+0.1614` | 0.7887 | `+0.1523` | 55 | 6.5 | 5.96 |
| `pretrained_v1_aug` | 43 | 0.8064 | 0.6555 | **0.6420** | `-0.0749` | 0.4591 | 0.8899 | `+0.0029` | 0.9563 | 0.8202 | `+0.1782` | 0.8323 | `+0.1768` | 55 | 6.6 | 6.04 |
| `pretrained_v1_aug` | 44 | 0.8001 | 0.6487 | **0.6252** | `-0.0611` | 0.4843 | 0.8856 | `-0.0024` | 0.9530 | 0.8168 | `+0.1916` | 0.8347 | `+0.1860` | 55 | 6.5 | 5.92 |

---

## 3. Métricas del Mejor Checkpoint (Referencia Complementaria)

| Receta | Mejor Accuracy | Mejor Balanced Acc | Mejor Macro-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |
|---|---:|---:|---:|---:|---:|---:|
| `pretrained_v1` *(Referencia)* | 0.8195 ± 0.0036 | 0.7313 ± 0.0155 | 0.7094 ± 0.0166 | 0.5283 ± 0.0178 | 0.8908 ± 0.0018 | 0.9548 ± 0.0003 |
| `pretrained_v1_ls` | 0.8127 ± 0.0021 | 0.7154 ± 0.0060 | 0.6901 ± 0.0021 | 0.5346 ± 0.0185 | 0.8832 ± 0.0028 | 0.9479 ± 0.0019 |
| `pretrained_v1_aug` | 0.8106 ± 0.0017 | 0.6679 ± 0.0090 | 0.6459 ± 0.0123 | 0.4654 ± 0.0411 | 0.8873 ± 0.0031 | 0.9537 ± 0.0021 |

---

## 4. Evaluación del Criterio de Adopción y Decisión (Adenda v3.1)

Reglas preregistradas respecto a la referencia `pretrained_v1` (`Macro-F1 = 0.6972`, `Balanced Acc = 0.7146`, `AUC MEL = 0.8890`):
1. `Macro-F1 >= referencia + 0.015` (`>= 0.7122`).
2. `Balanced Accuracy >= referencia - 0.010` (`>= 0.7046`).
3. `AUC MEL >= referencia` (`>= 0.8890`).

| Receta | Media Macro-F1 (`Δ vs Ref`) | Criterio 1 (`Δ >= +0.015`) | Media Bal. Acc (`Δ vs Ref`) | Criterio 2 (`Δ >= -0.010`) | Media AUC MEL (`Δ vs Ref`) | Criterio 3 (`Δ >= 0.000`) | ¿Cumple Adopción? |
|---|---:|:---:|---:|:---:|---:|:---:|:---:|
| `pretrained_v1_ls` | 0.6796 (`-0.0176`) | **FAIL** | 0.6995 (`-0.0151`) | **FAIL** | 0.8774 (`-0.0116`) | **FAIL** | **NO ADOPTAR** |
| `pretrained_v1_aug` | 0.6246 (`-0.0726`) | **FAIL** | 0.6469 (`-0.0677`) | **FAIL** | 0.8858 (`-0.0032`) | **FAIL** | **NO ADOPTAR** |

### Decisión Final de la Ronda de Regularización
- **Receta adoptada:** **`pretrained_v1`**
- **Justificación:** Ninguna de las dos variantes (`pretrained_v1_ls`, `pretrained_v1_aug`) cumple los criterios de adopción en validación (última época, media de 3 semillas): ambas reducen el Macro-F1 respecto a la referencia `pretrained_v1` (`0.6796` con `Δ = -0.0176` en `pretrained_v1_ls`, y `0.6246` con `Δ = -0.0726` en `pretrained_v1_aug`, frente al umbral requerido `>= 0.7122`), además de degradar `balanced_accuracy` en más de `-0.010` y reducir el `AUC de MEL`. Mientras que `pretrained_v1_ls` no reduce la brecha train–val en Macro-F1 (`+0.2541` vs `+0.2425` en la referencia), `pretrained_v1_aug` sí reduce la brecha a `+0.1771` (`Train-1500 Macro-F1 = 0.8016`), pero a costa de subajuste tanto en train como en val. Por regla preregistrada, **no se adopta ninguna variante** y la receta final sigue siendo **`pretrained_v1`**.

