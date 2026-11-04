# Cribado `main_v2_screen` (384×384, Validación) — Adenda v6.0

- **Fecha de generación:** 2026-11-03 20:41:54
- **Commit Git:** `7c66313`
- **Receta:** `pretrained_v2` (`input_size: 384`, `batch_size: 32`, dos fases, `cosine_warmup` 1e-5 → 5e-5 → 1e-6 en 40 épocas, `sqrt_balanced`, BN congeladas en Fase 2, `LayerNorm` entrenables en `convnext_tiny`).
- **Protocolo y semilla:** `grouped` (`ham10000_grouped_seed42.csv`, `seed=42`, `N_val = 1,419`).
- **Estado del conjunto de test:** **INTACTO (0 lecturas de test)**.

---

## 1. Métricas Globales por Modelo en Validación (`seed42`, 384×384)

### 1.1 Última Época (`last_model.keras` — Referencia Principal)

| Modelo | Parámetros | Batch | Épocas | s/época | Min/corrida | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR | Train-1500 Macro-F1 | Brecha Train–Val (Macro-F1) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 7,301,703 | 32 | 55 | 35.3 | 32.33 | 0.8344 | 0.7261 | **0.7333** | 0.8327 | 0.5535 | 0.9050 | 0.9653 | 0.9698 | `+0.2365` |
| `mobilenetv3` | 3,244,167 | 32 | 51 | 28.3 | 24.07 | 0.8484 | 0.7537 | **0.7565** | 0.8434 | 0.4780 | 0.9008 | 0.9661 | 0.9837 | `+0.2272` |
| `efficientnetv2s` | 20,661,095 | 32 | 55 | 34.7 | 31.77 | 0.8463 | 0.7491 | **0.7485** | 0.8425 | 0.4906 | 0.8804 | 0.9615 | 1.0000 | `+0.2515` |
| `convnext_tiny` | 28,018,791 | 32 | 54 | 37.0 | 33.28 | 0.8239 | 0.7436 | **0.7289** | 0.8236 | 0.4843 | 0.8985 | 0.9664 | 0.9897 | `+0.2608` |

### 1.2 Mejor Checkpoint (`best_model.keras` — Referencia Complementaria)

| Modelo | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |
|---|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 0.8302 | 0.7446 | **0.7397** | 0.8332 | 0.6101 | 0.8972 | 0.9643 |
| `mobilenetv3` | 0.8519 | 0.7507 | **0.7701** | 0.8481 | 0.5786 | 0.9061 | 0.9687 |
| `efficientnetv2s` | 0.8421 | 0.7532 | **0.7583** | 0.8423 | 0.6226 | 0.8984 | 0.9677 |
| `convnext_tiny` | 0.8344 | 0.7616 | **0.7558** | 0.8355 | 0.5346 | 0.8971 | 0.9658 |

---

## 2. F1 por Clase en Validación (`seed42`, 384×384)

### 2.1 Última Época (`last_model.keras`)

| Modelo | `akiec` (n=43) | `bcc` (n=77) | `bkl` (n=151) | `df` (n=17) | `mel` (n=159) | `nv` (n=950) | `vasc` (n=22) | **Macro-F1** | **Weighted-F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 0.6824 | 0.7904 | 0.6538 | 0.6154 | 0.5677 | 0.9187 | 0.9048 | **0.7333** | 0.8327 |
| `mobilenetv3` | 0.6341 | 0.7582 | 0.7055 | 0.7500 | 0.5672 | 0.9279 | 0.9524 | **0.7565** | 0.8434 |
| `efficientnetv2s` | 0.6292 | 0.7778 | 0.7256 | 0.7097 | 0.5436 | 0.9271 | 0.9268 | **0.7485** | 0.8425 |
| `convnext_tiny` | 0.5867 | 0.8144 | 0.6904 | 0.7586 | 0.5168 | 0.9097 | 0.8261 | **0.7289** | 0.8236 |

### 2.2 Mejor Checkpoint (`best_model.keras`)

| Modelo | `akiec` (n=43) | `bcc` (n=77) | `bkl` (n=151) | `df` (n=17) | `mel` (n=159) | `nv` (n=950) | `vasc` (n=22) | **Macro-F1** | **Weighted-F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 0.6739 | 0.7857 | 0.6810 | 0.6400 | 0.5791 | 0.9136 | 0.9048 | **0.7397** | 0.8332 |
| `mobilenetv3` | 0.6575 | 0.7485 | 0.7031 | 0.8000 | 0.6033 | 0.9282 | 0.9500 | **0.7701** | 0.8481 |
| `efficientnetv2s` | 0.7021 | 0.7974 | 0.6877 | 0.6897 | 0.5824 | 0.9219 | 0.9268 | **0.7583** | 0.8423 |
| `convnext_tiny` | 0.6829 | 0.8169 | 0.7033 | 0.7742 | 0.5556 | 0.9133 | 0.8444 | **0.7558** | 0.8355 |

---

## 3. Brecha Train–Val (`1,500` Imágenes de Train sin Aumento vs Validación, Última Época)

| Modelo | Train-1500 Macro-F1 | Val Macro-F1 | Brecha Macro-F1 (Train − Val) | Train-1500 Bal. Acc | Val Bal. Acc | Brecha Bal. Acc (Train − Val) |
|---|---:|---:|---:|---:|---:|---:|
| `densenet121` | 0.9698 | 0.7333 | `+0.2365` | 0.9792 | 0.7261 | `+0.2531` |
| `mobilenetv3` | 0.9837 | 0.7565 | `+0.2272` | 0.9861 | 0.7537 | `+0.2324` |
| `efficientnetv2s` | 1.0000 | 0.7485 | `+0.2515` | 1.0000 | 0.7491 | `+0.2509` |
| `convnext_tiny` | 0.9897 | 0.7289 | `+0.2608` | 0.9943 | 0.7436 | `+0.2507` |

---

## 4. Efecto de la Resolución: `384×384` (`pretrained_v2`) vs `224×224` (`suite_main_v1`, `seed42`)

### 4.1 Última Época (`last_model.keras`)

| Modelo | Resolución | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | AUC Macro OvR | Brecha Train–Val F1 | s/época | Min/corrida |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 224×224 | 0.8134 | 0.7076 | 0.7048 | 0.8133 | 0.4654 | 0.8801 | 0.9595 | `+0.2476` | 12.6 | 11.51 |
| `densenet121` | 384×384 | 0.8344 | 0.7261 | **0.7333** | 0.8327 | 0.5535 | 0.9050 | 0.9653 | `+0.2365` | 35.3 | 32.33 |
| **`Δ densenet121 (384 − 224)`** | — | `+0.0210` | `+0.0185` | **`+0.0285`** | `+0.0194` | `+0.0881` | `+0.0249` | `+0.0059` | `-0.0111` | `+22.7` | `+20.82` |
| `mobilenetv3` | 224×224 | 0.8113 | 0.7145 | 0.6884 | 0.8118 | 0.4969 | 0.8920 | 0.9547 | `+0.2573` | 7.1 | 6.47 |
| `mobilenetv3` | 384×384 | 0.8484 | 0.7537 | **0.7565** | 0.8434 | 0.4780 | 0.9008 | 0.9661 | `+0.2272` | 28.3 | 24.07 |
| **`Δ mobilenetv3 (384 − 224)`** | — | `+0.0370` | `+0.0393` | **`+0.0681`** | `+0.0315` | `-0.0189` | `+0.0088` | `+0.0114` | `-0.0301` | `+21.3` | `+17.60` |

### 4.2 Mejor Checkpoint (`best_model.keras`)

| Modelo | Resolución | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | AUC Macro OvR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 224×224 | 0.8085 | 0.7125 | 0.7049 | 0.8117 | 0.5220 | 0.8808 | 0.9597 |
| `densenet121` | 384×384 | 0.8302 | 0.7446 | **0.7397** | 0.8332 | 0.6101 | 0.8972 | 0.9643 |
| **`Δ densenet121 (384 − 224)`** | — | `+0.0217` | `+0.0321` | **`+0.0349`** | `+0.0215` | `+0.0881` | `+0.0164` | `+0.0046` |
| `mobilenetv3` | 224×224 | 0.8169 | 0.7372 | 0.6993 | 0.8181 | 0.5409 | 0.8933 | 0.9552 |
| `mobilenetv3` | 384×384 | 0.8519 | 0.7507 | **0.7701** | 0.8481 | 0.5786 | 0.9061 | 0.9687 |
| **`Δ mobilenetv3 (384 − 224)`** | — | `+0.0349` | `+0.0135` | **`+0.0708`** | `+0.0299` | `+0.0377` | `+0.0128` | `+0.0136` |

---

## 5. Ranking y Selección de los 2 Modelos con Mayor Macro-F1 de Última Época

| Posición | Modelo | Macro-F1 (Últ. Época) | Balanced Acc (Últ. Época) | Weighted-F1 (Últ. Época) | Accuracy (Últ. Época) | Macro-F1 (Mejor Ckpt) |
|:---:|---|---:|---:|---:|---:|---:|
| **1** | `mobilenetv3` **(Top-2)** | **0.7565** | 0.7537 | 0.8434 | 0.8484 | 0.7701 |
| **2** | `efficientnetv2s` **(Top-2)** | **0.7485** | 0.7491 | 0.8425 | 0.8463 | 0.7583 |
| **3** | `densenet121` | **0.7333** | 0.7261 | 0.8327 | 0.8344 | 0.7397 |
| **4** | `convnext_tiny` | **0.7289** | 0.7436 | 0.8236 | 0.8239 | 0.7558 |

- **Los dos modelos con mayor Macro-F1 de última época en `main_v2_screen` (384×384) son:** **`mobilenetv3`** (`Macro-F1 = 0.7565`) y **`efficientnetv2s`** (`Macro-F1 = 0.7485`).

