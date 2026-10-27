# Fase E — Evaluación Única en Test (`suite_main_v1`)

- **Commit y tag evaluados:** `9fd4561` (`suite-main-v1-frozen` → `9fd4561`); `force_retest = False`.
- **Fecha de la evaluación de test:** 2026-10-27 17:55:09 (única; `TEST_DONE.json`).
- **Fecha de generación del informe:** 2026-10-27 18:10:25 (sin nueva inferencia: solo archivos guardados).
- **Split:** protocolo B, `ham10000_grouped_seed42.csv` (agrupado por `lesion_id`), test `N = 1,431`.

### Preregistro (fijado en val antes de abrir test)

- **Candidato principal ENS-9:** promedio de probabilidades de `{densenet121, mobilenetv3, densenet121_bilstm}` × semillas `{42, 43, 44}` (9 modelos, receta `pretrained_v1`).
- **Checkpoint:** `last_model.keras` (última época de cada corrida). **TTA:** desactivado.
- **Regla del umbral MEL:** barrido de `t` en `[0.05, 0.60]` (paso `0.01`); intervalo contiguo que cumple los 4 criterios del gate en val; `t` = punto medio redondeado a `0.01`. Decisión: MEL si `p_mel >= t`; si no, `argmax` del resto.
- **Resultado con val re-predicho** (`predict_last_model_on_split`, misma función que test): intervalo `[0.12, 0.27]` (16 puntos), **`t = 0.20`**.
- **Con val guardado** (`val_last_probs.npy`, referencia): intervalo `[0.12, 0.27]`, `t = 0.20` — **coincidente**.

---

## 1. Resultado principal — ENS-9

### 1.1 Punto de operación `t = 0.20`

| Métrica | Val | Test | IC 95% test | Δ val→test | Gate test |
|---|---:|---:|---|---:|:---:|
| Accuracy | 0.8197 | **0.8022** | [0.7827, 0.8225] | -0.0175 | ✓ (≥ 0.80) |
| Balanced accuracy | 0.7255 | **0.6127** | [0.5586, 0.6660] | -0.1129 | ✗ (≥ 0.65) |
| Macro-F1 | 0.7293 | **0.6484** | [0.5928, 0.6963] | -0.0809 | ✗ (≥ 0.65) |
| Weighted-F1 | 0.8265 | **0.8069** | [0.7863, 0.8273] | -0.0195 | — |
| Sensibilidad MEL | 0.7107 | **0.7044** | [0.6397, 0.7770] | -0.0063 | ✓ (≥ 0.65) |
| Especificidad MEL | 0.9049 | **0.8970** | [0.8805, 0.9147] | -0.0079 | — |
| AUC MEL | 0.9082 | **0.9166** | [0.8979, 0.9351] | +0.0084 | — |
| AUC macro (OvR) | 0.9662 | **0.9508** | [0.9384, 0.9614] | -0.0154 | — |

**Gate en test: NO ALCANZADO (2/4 criterios).** Cumple accuracy y sensibilidad MEL; no cumple balanced accuracy (`0.6127`) ni Macro-F1 (`0.6484`, a `0.0016` del umbral).

### 1.2 Decisión `argmax` (referencia)

| Métrica | Val | Test | IC 95% test | Δ val→test | Gate test |
|---|---:|---:|---|---:|:---:|
| Accuracy | 0.8407 | 0.8183 | [0.7973, 0.8393] | -0.0224 | ✓ (≥ 0.80) |
| Balanced accuracy | 0.7203 | 0.6136 | [0.5605, 0.6681] | -0.1067 | ✗ (≥ 0.65) |
| Macro-F1 | 0.7296 | 0.6565 | [0.6005, 0.7030] | -0.0731 | ✓ (≥ 0.65) |
| Weighted-F1 | 0.8365 | 0.8127 | [0.7904, 0.8343] | -0.0238 | — |
| Sensibilidad MEL | 0.4654 | 0.4906 | [0.4201, 0.5638] | +0.0252 | ✗ (≥ 0.65) |
| Especificidad MEL | 0.9662 | 0.9560 | [0.9442, 0.9675] | -0.0102 | — |
| AUC MEL | 0.9082 | 0.9166 | [0.8979, 0.9351] | +0.0084 | — |
| AUC macro (OvR) | 0.9662 | 0.9508 | [0.9384, 0.9614] | -0.0154 | — |

> IC 95%: bootstrap percentil, 1000 remuestreos (`default_rng(42)`). Los IC de accuracy, balanced accuracy, Macro-F1 y sensibilidad, especificidad y AUC de MEL en `t` son los guardados por la Fase E; el resto se calcularon después sobre `ens9_test_probs.npy` guardado con el mismo esquema de remuestreo (verificado: reproduce exactamente los 6 IC guardados). Val = val re-predicho (`phase_e/val_repredicted/`).

---

## 2. Por clase en test — ENS-9 en `t = 0.20`

| Clase | Precisión val | Precisión test | Recall val | Recall test | F1 val | F1 test | Soporte val | Soporte test |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | 0.8125 | 0.4839 | 0.5532 | **0.3261** | 0.6582 | 0.3896 | 47 | 46 |
| `bcc` | 0.7333 | 0.7213 | 0.7432 | **0.5946** | 0.7383 | 0.6519 | 74 | 74 |
| `bkl` | 0.6980 | 0.6842 | 0.6624 | **0.6624** | 0.6797 | 0.6731 | 157 | 157 |
| `df` | 0.6667 | 0.8750 | 0.6250 | **0.4118** | 0.6452 | 0.5600 | 16 | 17 |
| `mel` | 0.4829 | 0.4609 | 0.7107 | **0.7044** | 0.5751 | 0.5572 | 159 | 159 |
| `nv` | 0.9349 | 0.9251 | 0.8841 | **0.8894** | 0.9088 | 0.9069 | 958 | 958 |
| `vasc` | 0.9000 | 0.9333 | 0.9000 | **0.7000** | 0.9000 | 0.8000 | 20 | 20 |

### 2.1 Matriz de confusión (conteos)

| Real \ Predicho | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **15** | 4 | 14 | 0 | 13 | 0 | 0 |
| `bcc` | 4 | **44** | 5 | 1 | 5 | 15 | 0 |
| `bkl` | 5 | 4 | **104** | 0 | 27 | 17 | 0 |
| `df` | 2 | 3 | 1 | **7** | 1 | 3 | 0 |
| `mel` | 5 | 1 | 9 | 0 | **112** | 31 | 1 |
| `nv` | 0 | 4 | 19 | 0 | 83 | **852** | 0 |
| `vasc` | 0 | 1 | 0 | 0 | 2 | 3 | **14** |

### 2.2 Matriz de confusión normalizada por fila (recall)

| Real \ Predicho | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **0.326** | 0.087 | 0.304 | 0.000 | 0.283 | 0.000 | 0.000 |
| `bcc` | 0.054 | **0.595** | 0.068 | 0.014 | 0.068 | 0.203 | 0.000 |
| `bkl` | 0.032 | 0.025 | **0.662** | 0.000 | 0.172 | 0.108 | 0.000 |
| `df` | 0.118 | 0.176 | 0.059 | **0.412** | 0.059 | 0.176 | 0.000 |
| `mel` | 0.031 | 0.006 | 0.057 | 0.000 | **0.704** | 0.195 | 0.006 |
| `nv` | 0.000 | 0.004 | 0.020 | 0.000 | 0.087 | **0.889** | 0.000 |
| `vasc` | 0.000 | 0.050 | 0.000 | 0.000 | 0.100 | 0.150 | **0.700** |

---

## 3. Candidatos secundarios — informativos, no seleccionados

Se evaluaron en la misma pasada única de test con las reglas preregistradas. **No se usan para elegir modelo después de ver test**; el resultado de la tesis es ENS-9.

### 3.1 Ensembles

| Ensemble | Modelos | Decisión (`t`) | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | Macro-F1 `argmax` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `ENS-9 (principal)` | 9 | `t = 0.20` | 0.8022 | 0.6127 | 0.6484 | 0.8069 | 0.7044 | 0.9166 | 0.6565 |
| `ens_4_pretrained` | 12 | `t = 0.18` | 0.8008 | 0.6268 | 0.6641 | 0.8067 | 0.7044 | 0.9184 | 0.6662 |
| `ens_all_5` | 15 | `t = 0.18` | 0.7987 | 0.6119 | 0.6507 | 0.8043 | 0.7296 | 0.9174 | 0.6523 |
| `ens_densenet121_3seeds` | 3 | `argmax` (gate no alcanzado en val) | 0.8050 | 0.6203 | 0.6401 | 0.8039 | 0.4906 | 0.8898 | 0.6401 |
| `ens_resnet50_3seeds` | 3 | `argmax` (gate no alcanzado en val) | 0.8022 | 0.6024 | 0.6375 | 0.7973 | 0.4403 | 0.9015 | 0.6375 |
| `ens_mobilenetv3_3seeds` | 3 | `argmax` (gate no alcanzado en val) | 0.7980 | 0.6035 | 0.6235 | 0.7931 | 0.4277 | 0.8866 | 0.6235 |
| `ens_densenet121_bilstm_3seeds` | 3 | `t = 0.11` | 0.7939 | 0.5591 | 0.6070 | 0.7961 | 0.7233 | 0.9127 | 0.6237 |
| `ens_cnn_bilstm_3seeds` | 3 | `argmax` (gate no alcanzado en val) | 0.7435 | 0.4931 | 0.5070 | 0.7433 | 0.3711 | 0.8698 | 0.5070 |

### 3.2 Corridas individuales por arquitectura (`argmax`, media ± desviación estándar poblacional, 3 semillas)

| Arquitectura | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | AUC macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 0.7952 ± 0.0023 | 0.6129 ± 0.0047 | 0.6291 ± 0.0056 | 0.7954 ± 0.0022 | 0.4822 ± 0.0258 | 0.8826 ± 0.0047 | 0.9344 ± 0.0030 |
| `resnet50` | 0.7978 ± 0.0079 | 0.5996 ± 0.0111 | 0.6318 ± 0.0147 | 0.7939 ± 0.0081 | 0.4403 ± 0.0388 | 0.8893 ± 0.0075 | 0.9250 ± 0.0029 |
| `mobilenetv3` | 0.7911 ± 0.0040 | 0.5997 ± 0.0079 | 0.6177 ± 0.0041 | 0.7880 ± 0.0035 | 0.4486 ± 0.0030 | 0.8812 ± 0.0049 | 0.9283 ± 0.0006 |
| `densenet121_bilstm` | 0.8104 ± 0.0056 | 0.5748 ± 0.0099 | 0.6226 ± 0.0192 | 0.8031 ± 0.0046 | 0.5010 ± 0.0415 | 0.8983 ± 0.0019 | 0.9406 ± 0.0024 |
| `cnn_bilstm` | 0.7263 ± 0.0105 | 0.4832 ± 0.0077 | 0.4917 ± 0.0137 | 0.7292 ± 0.0072 | 0.3816 ± 0.0385 | 0.8584 ± 0.0010 | 0.9102 ± 0.0037 |

---

## 4. Comparación con el paper de referencia

Rajeshkumar & Chowdhary (2026), *Improved CNN with BiLSTM model for early melanoma and skin lesion classification*, Front. Artif. Intell. 9:1808770 — cifras del abstract.

| Modelo | Protocolo de split | Accuracy | F1 (paper, promedio no especificado) | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|---:|
| CNN-BiLSTM del paper (abstract) | Por imagen (inferido: 7,010 train = 70% de 10,015) | 94.82% | 93.35% | — | — |
| ENS-9, `t = 0.20` (este trabajo) | B: agrupado por `lesion_id` | 80.22% | — | 64.84% | 80.69% |
| ENS-9, `argmax` (este trabajo) | B | 81.83% | — | 65.65% | 81.27% |
| `cnn_bilstm` individual, media ± std 3 semillas (`argmax`) | B | 72.63 ± 1.05% | — | 49.17 ± 1.37% | 72.92 ± 0.72% |
| `ens_cnn_bilstm_3seeds` (`argmax`) | B | 74.35% | — | 50.70% | 74.33% |

**Cómo leer la comparación:**

- **F1 comparado:** el paper no indica si su F1 es macro o ponderado. En el paper, el promedio macro de la Tabla 4 (94.73%) queda cerca del F1 del abstract (93.35%), lo que sugiere un promedio macro. Por eso se muestran ambos: nuestro **Macro-F1** es la comparación más conservadora y el **Weighted-F1** la más favorable (con 67% de `nv` en test, el Weighted-F1 queda dominado por esa clase).
- **El protocolo de split difiere:** el paper usa, por lo inferido, un split por imagen, donde fotos de la misma lesión pueden caer en train y test; la literatura atribuye a esa fuga una inflación de 5 a 10 puntos. Este trabajo usa el protocolo B (agrupado por `lesion_id`), sin lesiones compartidas entre particiones. Las cifras **no son directamente comparables**; la brecha mezcla diferencias de protocolo, de receta y de modelo.
- **Coherencia interna del paper:** el abstract (94.82% / 93.35%) no coincide con sus Tablas 3 y 5 (98.7% / 97.7%); ver `docs/specs/guia_replicacion_cnn_bilstm.md` §6.
- **`cnn_bilstm` no replica la receta del paper:** `scratch_v1` usa `batch_size=64` y `cosine_warmup` en vez de `batch_size=32` y `ReduceLROnPlateau`, y no incluye la fusión con descriptores ABCD.

---

## 5. Limitaciones

- **Clases con pocos casos en test:** `df` (17), `vasc` (20), `akiec` (46). Un caso de `df` mueve su recall en ~0.06, y las métricas macro (balanced accuracy, Macro-F1) heredan esa varianza; de ahí los IC anchos (`Macro-F1` [0.5928, 0.6963]).
- **Caída val→test:** Macro-F1 `0.7293` → `0.6484` (`-0.0809`) y balanced accuracy `-0.1129`. La sensibilidad MEL se sostiene (`0.7107` → `0.7044`); la caída se concentra en el recall de `akiec` (`0.55` → `0.33`), `df` (`0.62` → `0.41`), `vasc` (`0.90` → `0.70`), `bcc` (`0.74` → `0.59`).
- **Selección en val:** la composición de ENS-9 y la regla del umbral se eligieron a partir de resultados de val (Fase D2 y Adenda v3.1), y el umbral MEL se fijó en val. La estimación en val de ese candidato es optimista por construcción; la cifra válida es la de test.
- **Un solo dataset:** HAM10000; sin validación externa (otros centros, dermatoscopios o poblaciones).
- **Resolución de 224 px:** las imágenes se redimensionan a 224×224, lo que puede borrar detalles finos de la lesión.
- **Umbral MEL fijado en val:** `t = 0.20` no se reajusta en test. Si la prevalencia de MEL cambia, la relación sensibilidad/especificidad cambia también.

## Artefactos

Copias versionadas en [`fase_e/`](fase_e/): `preregistro.json`, `mel_operating_point.json`, `ens9_test_summary.json`, `ens9_test_confusion_matrix.csv`, `ens9_test_confusion_matrix_normalized.csv`, `ens9_test_classification_report.txt`. Los `.npy` y `.keras` permanecen en `training/experiments/suite_main_v1/` (ignorados por git).

## Historial de cambios
- **2026-10-27:** Informe final de la Fase E (Adenda v4.0), generado con `training/scripts/report_phase_e.py` a partir de los archivos guardados de la evaluación única de test.
