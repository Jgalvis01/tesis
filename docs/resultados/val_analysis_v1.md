# Análisis de Validación — Fase D2 (`suite_main_v1`, Adenda v3.0)

- **Fecha:** 2026-10-26 20:52:32
- **Conjunto evaluado:** Exclusivamente `val` (`1 431` imágenes, `ham10000_grouped_seed42.csv`) y subconjunto fijo de `train` (`1 500` imágenes sin aumento) para medir la brecha `train–val`.
- **Estado del conjunto de `test`:** **INTACTO (0 lecturas)**.
- **Referencia principal:** Última época (`val_last_probs.npy` y `last_model.keras`). El mejor checkpoint (`val_probs.npy`) se reporta aparte.

---

## 1. Gate aclarado (por arquitectura y semilla)

### ¿Qué significa `(0/3)` y `(1/3)` en el reporte de la suite?
En `suite_main_v1.md`, la notación `FAIL (k/3)` o `PASS (k/3)` indica **cuántas de las 3 semillas (`seed42`, `seed43`, `seed44`) cumplen simultáneamente los 4 criterios del gate**:
1. `accuracy >= 0.80`
2. `balanced_accuracy >= 0.65`
3. `macro_f1 >= 0.65`
4. `mel_sensitivity (recall MEL) >= 0.65`

- **Con `argmax` puro (`0/15` corridas pasan los 4 criterios a la vez):** Las 4 arquitecturas preentrenadas cumplen holgadamente 3 de los 4 criterios (`accuracy ≈ 0.80–0.82`, `balanced_accuracy ≈ 0.65–0.75`, `macro_f1 ≈ 0.66–0.73`), pero **todas fallan únicamente `mel_recall >= 0.65`** bajo `argmax` (`mel_recall ≈ 0.40–0.56`), salvo `resnet50 seed44` en su mejor checkpoint que alcanza `mel_recall = 0.6981` pero cae a `accuracy = 0.7806 < 0.80`. Por su parte, `cnn_bilstm` (entrenado desde cero) falla los 4 criterios bajo `argmax`.
- **Con ajuste de umbral de MEL (`t` barrido en `0.05..0.60`):** Al reducir `t` para elevar `mel_recall >= 0.65`, algunas predicciones de `nv`/`bkl` pasan a `mel`, reduciendo `accuracy` en `~1.0–2.5%`. Solo `densenet121_bilstm (seed42)` en su mejor checkpoint mantiene simultáneamente `accuracy = 0.8001 >= 0.80` y `mel_recall = 0.6541 >= 0.65` (de ahí el `(1/3)`), mientras que en las demás corridas individuales alcanzar `mel_recall >= 0.65` sitúa la `accuracy` entre `0.780` y `0.799`.

### 1.1 Desglose de los 4 criterios — Última Época (`val_last_probs.npy`, `argmax` puro)

| Arquitectura | Seed | Accuracy (`≥0.80`) | Balanced Acc (`≥0.65`) | Macro-F1 (`≥0.65`) | Sens. MEL (`≥0.65`) | Criterios cumplidos | Criterio(s) fallido(s) | ¿Pasa con umbral `t` MEL? |
|---|---:|---:|---:|---:|---:|:---:|---|:---:|
| `densenet121` | 42 | 0.8134 (PASS) | 0.7076 (PASS) | 0.7048 (PASS) | 0.4654 (**FAIL**) | 3/4 | mel(0.4654<0.65) | No (a mel≥0.65: acc=0.7792) |
| `densenet121` | 43 | 0.8085 (PASS) | 0.7050 (PASS) | 0.6950 (PASS) | 0.4340 (**FAIL**) | 3/4 | mel(0.4340<0.65) | No (a mel≥0.65: acc=0.7883) |
| `densenet121` | 44 | 0.8001 (PASS) | 0.6993 (PASS) | 0.6854 (PASS) | 0.4969 (**FAIL**) | 3/4 | mel(0.4969<0.65) | No (a mel≥0.65: acc=0.7876) |
| `resnet50` | 42 | 0.8141 (PASS) | 0.6566 (PASS) | 0.6592 (PASS) | 0.3962 (**FAIL**) | 3/4 | mel(0.3962<0.65) | No (a mel≥0.65: acc=0.7883) |
| `resnet50` | 43 | 0.8113 (PASS) | 0.6426 (**FAIL**) | 0.6557 (PASS) | 0.4151 (**FAIL**) | 2/4 | bal(0.6426<0.65), mel(0.4151<0.65) | No (a mel≥0.65: acc=0.7855) |
| `resnet50` | 44 | 0.8029 (PASS) | 0.6678 (PASS) | 0.6774 (PASS) | 0.4591 (**FAIL**) | 3/4 | mel(0.4591<0.65) | No (a mel≥0.65: acc=0.7708) |
| `mobilenetv3` | 42 | 0.8113 (PASS) | 0.7145 (PASS) | 0.6884 (PASS) | 0.4969 (**FAIL**) | 3/4 | mel(0.4969<0.65) | No (a mel≥0.65: acc=0.7806) |
| `mobilenetv3` | 43 | 0.8218 (PASS) | 0.7297 (PASS) | 0.7169 (PASS) | 0.4843 (**FAIL**) | 3/4 | mel(0.4843<0.65) | No (a mel≥0.65: acc=0.7862) |
| `mobilenetv3` | 44 | 0.8197 (PASS) | 0.6995 (PASS) | 0.6863 (PASS) | 0.5409 (**FAIL**) | 3/4 | mel(0.5409<0.65) | PASS (`t=0.17`, acc=0.8001) |
| `densenet121_bilstm` | 42 | 0.8169 (PASS) | 0.6516 (PASS) | 0.6727 (PASS) | 0.4654 (**FAIL**) | 3/4 | mel(0.4654<0.65) | No (a mel≥0.65: acc=0.7799) |
| `densenet121_bilstm` | 43 | 0.8134 (PASS) | 0.6750 (PASS) | 0.6966 (PASS) | 0.4717 (**FAIL**) | 3/4 | mel(0.4717<0.65) | No (a mel≥0.65: acc=0.7799) |
| `densenet121_bilstm` | 44 | 0.8127 (PASS) | 0.6553 (PASS) | 0.6834 (PASS) | 0.4780 (**FAIL**) | 3/4 | mel(0.4780<0.65) | No (a mel≥0.65: acc=0.7925) |
| `cnn_bilstm` | 42 | 0.7268 (**FAIL**) | 0.5772 (**FAIL**) | 0.5546 (**FAIL**) | 0.3208 (**FAIL**) | 0/4 | acc(0.7268<0.80), bal(0.5772<0.65), f1(0.5546<0.65), mel(0.3208<0.65) | No (a mel≥0.65: acc=0.6820) |
| `cnn_bilstm` | 43 | 0.7435 (**FAIL**) | 0.5602 (**FAIL**) | 0.5528 (**FAIL**) | 0.3774 (**FAIL**) | 0/4 | acc(0.7435<0.80), bal(0.5602<0.65), f1(0.5528<0.65), mel(0.3774<0.65) | No (a mel≥0.65: acc=0.7044) |
| `cnn_bilstm` | 44 | 0.7512 (**FAIL**) | 0.5754 (**FAIL**) | 0.5856 (**FAIL**) | 0.4214 (**FAIL**) | 0/4 | acc(0.7512<0.80), bal(0.5754<0.65), f1(0.5856<0.65), mel(0.4214<0.65) | No (a mel≥0.65: acc=0.7121) |

### 1.2 Desglose de los 4 criterios — Mejor Checkpoint (`val_probs.npy`, reportado aparte)

| Arquitectura | Seed | Accuracy (`≥0.80`) | Balanced Acc (`≥0.65`) | Macro-F1 (`≥0.65`) | Sens. MEL (`≥0.65`) | Criterios cumplidos | Criterio(s) fallido(s) | ¿Pasa con umbral `t` MEL? |
|---|---:|---:|---:|---:|---:|:---:|---|:---:|
| `densenet121` | 42 | 0.8085 (PASS) | 0.7125 (PASS) | 0.7049 (PASS) | 0.5220 (**FAIL**) | 3/4 | mel(0.5220<0.65) | No (a mel≥0.65: acc=0.7869) |
| `densenet121` | 43 | 0.8148 (PASS) | 0.7159 (PASS) | 0.7048 (PASS) | 0.4906 (**FAIL**) | 3/4 | mel(0.4906<0.65) | No (a mel≥0.65: acc=0.7966) |
| `densenet121` | 44 | 0.7911 (**FAIL**) | 0.7399 (PASS) | 0.6955 (PASS) | 0.5597 (**FAIL**) | 2/4 | acc(0.7911<0.80), mel(0.5597<0.65) | No (a mel≥0.65: acc=0.7631) |
| `resnet50` | 42 | 0.8029 (PASS) | 0.7009 (PASS) | 0.6894 (PASS) | 0.4780 (**FAIL**) | 3/4 | mel(0.4780<0.65) | No (a mel≥0.65: acc=0.7687) |
| `resnet50` | 43 | 0.7932 (**FAIL**) | 0.6860 (PASS) | 0.6763 (PASS) | 0.4780 (**FAIL**) | 2/4 | acc(0.7932<0.80), mel(0.4780<0.65) | No (a mel≥0.65: acc=0.7687) |
| `resnet50` | 44 | 0.7806 (**FAIL**) | 0.7044 (PASS) | 0.6941 (PASS) | 0.6981 (PASS) | 3/4 | acc(0.7806<0.80) | No (a mel≥0.65: acc=0.7841) |
| `mobilenetv3` | 42 | 0.8169 (PASS) | 0.7372 (PASS) | 0.6993 (PASS) | 0.5409 (**FAIL**) | 3/4 | mel(0.5409<0.65) | No (a mel≥0.65: acc=0.7820) |
| `mobilenetv3` | 43 | 0.8246 (PASS) | 0.7466 (PASS) | 0.7328 (PASS) | 0.5031 (**FAIL**) | 3/4 | mel(0.5031<0.65) | No (a mel≥0.65: acc=0.7932) |
| `mobilenetv3` | 44 | 0.8169 (PASS) | 0.7101 (PASS) | 0.6961 (PASS) | 0.5409 (**FAIL**) | 3/4 | mel(0.5409<0.65) | No (a mel≥0.65: acc=0.7945) |
| `densenet121_bilstm` | 42 | 0.8169 (PASS) | 0.6683 (PASS) | 0.6931 (PASS) | 0.5157 (**FAIL**) | 3/4 | mel(0.5157<0.65) | **PASS** (`t=0.14`, acc=0.8050) |
| `densenet121_bilstm` | 43 | 0.8141 (PASS) | 0.6835 (PASS) | 0.7053 (PASS) | 0.4717 (**FAIL**) | 3/4 | mel(0.4717<0.65) | No (a mel≥0.65: acc=0.7806) |
| `densenet121_bilstm` | 44 | 0.8176 (PASS) | 0.6694 (PASS) | 0.7043 (PASS) | 0.4591 (**FAIL**) | 3/4 | mel(0.4591<0.65) | No (a mel≥0.65: acc=0.7911) |
| `cnn_bilstm` | 42 | 0.7526 (**FAIL**) | 0.6287 (**FAIL**) | 0.5941 (**FAIL**) | 0.3899 (**FAIL**) | 0/4 | acc(0.7526<0.80), bal(0.6287<0.65), f1(0.5941<0.65), mel(0.3899<0.65) | No (a mel≥0.65: acc=0.7044) |
| `cnn_bilstm` | 43 | 0.7435 (**FAIL**) | 0.5924 (**FAIL**) | 0.5871 (**FAIL**) | 0.5157 (**FAIL**) | 0/4 | acc(0.7435<0.80), bal(0.5924<0.65), f1(0.5871<0.65), mel(0.5157<0.65) | No (a mel≥0.65: acc=0.7177) |
| `cnn_bilstm` | 44 | 0.7561 (**FAIL**) | 0.5856 (**FAIL**) | 0.5987 (**FAIL**) | 0.4088 (**FAIL**) | 0/4 | acc(0.7561<0.80), bal(0.5856<0.65), f1(0.5987<0.65), mel(0.4088<0.65) | No (a mel≥0.65: acc=0.6932) |

---

## 2. Métricas por clase (última época, media ± std entre semillas)

| Clase | Soporte (`val`) | Métrica | `densenet121` | `resnet50` | `mobilenetv3` | `densenet121_bilstm` | `cnn_bilstm` | Media (4 preentrenadas) |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `akiec` | 47 | Precisión | 0.6543 ± 0.0336 | 0.6266 ± 0.0630 | 0.6479 ± 0.0304 | 0.6602 ± 0.0340 | 0.4450 ± 0.0238 | 0.6472 |
| `akiec` | 47 | Recall | 0.6099 ± 0.0362 | 0.4610 ± 0.0783 | 0.5390 ± 0.0558 | 0.4113 ± 0.0265 | 0.3688 ± 0.0723 | 0.5053 |
| `akiec` | 47 | **F1** | 0.6299 ± 0.0165 | 0.5305 ± 0.0749 | 0.5880 ± 0.0456 | 0.5063 ± 0.0242 | 0.4014 ± 0.0523 | 0.5637 |
| `bcc` | 74 | Precisión | 0.7159 ± 0.0229 | 0.6742 ± 0.0091 | 0.6627 ± 0.0444 | 0.7299 ± 0.0205 | 0.5310 ± 0.0253 | 0.6957 |
| `bcc` | 74 | Recall | 0.7477 ± 0.0169 | 0.7162 ± 0.0292 | 0.6982 ± 0.0064 | 0.6396 ± 0.0459 | 0.7252 ± 0.0319 | 0.7005 |
| `bcc` | 74 | **F1** | 0.7314 ± 0.0187 | 0.6941 ± 0.0098 | 0.6792 ± 0.0235 | 0.6803 ± 0.0192 | 0.6123 ± 0.0176 | 0.6962 |
| `bkl` | 157 | Precisión | 0.5493 ± 0.0051 | 0.5545 ± 0.0168 | 0.5870 ± 0.0346 | 0.5847 ± 0.0010 | 0.4339 ± 0.0371 | 0.5689 |
| `bkl` | 157 | Recall | 0.6985 ± 0.0159 | 0.6688 ± 0.0290 | 0.6964 ± 0.0060 | 0.6815 ± 0.0138 | 0.5754 ± 0.0079 | 0.6863 |
| `bkl` | 157 | **F1** | 0.6149 ± 0.0067 | 0.6062 ± 0.0205 | 0.6363 ± 0.0180 | 0.6293 ± 0.0062 | 0.4936 ± 0.0224 | 0.6217 |
| `df` | 16 | Precisión | 0.6667 ± 0.0000 | 0.5889 ± 0.0685 | 0.5430 ± 0.0326 | 0.7186 ± 0.0907 | 0.3826 ± 0.0967 | 0.6293 |
| `df` | 16 | Recall | 0.6250 ± 0.0000 | 0.5625 ± 0.0510 | 0.6667 ± 0.0295 | 0.6250 ± 0.0510 | 0.3333 ± 0.0295 | 0.6198 |
| `df` | 16 | **F1** | 0.6452 ± 0.0000 | 0.5753 ± 0.0594 | 0.5984 ± 0.0311 | 0.6679 ± 0.0667 | 0.3530 ± 0.0586 | 0.6217 |
| `mel` | 159 | Precisión | 0.5456 ± 0.0243 | 0.5775 ± 0.0203 | 0.6191 ± 0.0223 | 0.5520 ± 0.0159 | 0.4605 ± 0.0147 | 0.5736 |
| `mel` | 159 | Recall | 0.4654 ± 0.0257 | 0.4235 ± 0.0264 | 0.5073 ± 0.0243 | 0.4717 ± 0.0051 | 0.3732 ± 0.0412 | 0.4670 |
| `mel` | 159 | **F1** | 0.5015 ± 0.0150 | 0.4875 ± 0.0100 | 0.5568 ± 0.0077 | 0.5085 ± 0.0051 | 0.4103 ± 0.0211 | 0.5136 |
| `nv` | 958 | Precisión | 0.9182 ± 0.0023 | 0.9069 ± 0.0054 | 0.9157 ± 0.0040 | 0.9035 ± 0.0032 | 0.8905 ± 0.0029 | 0.9111 |
| `nv` | 958 | Recall | 0.8977 ± 0.0074 | 0.9245 ± 0.0087 | 0.9109 ± 0.0057 | 0.9283 ± 0.0057 | 0.8542 ± 0.0150 | 0.9154 |
| `nv` | 958 | **F1** | 0.9078 ± 0.0039 | 0.9156 ± 0.0052 | 0.9133 ± 0.0010 | 0.9157 ± 0.0026 | 0.8719 ± 0.0069 | 0.9131 |
| `vasc` | 20 | Precisión | 0.7926 ± 0.0303 | 0.8471 ± 0.0436 | 0.8451 ± 0.0465 | 0.8981 ± 0.0386 | 0.8569 ± 0.0586 | 0.8457 |
| `vasc` | 20 | Recall | 0.8833 ± 0.0236 | 0.8333 ± 0.0624 | 0.9833 ± 0.0236 | 0.8667 ± 0.0236 | 0.7667 ± 0.0236 | 0.8917 |
| `vasc` | 20 | **F1** | 0.8349 ± 0.0164 | 0.8397 ± 0.0499 | 0.9083 ± 0.0312 | 0.8816 ± 0.0224 | 0.8076 ± 0.0187 | 0.8661 |

### Las 3 clases que más restan Macro-F1
1. **`mel` (melanoma, soporte = 159):** F1 medio en preentrenadas = **`0.5136`** (`cnn_bilstm`: `0.4103`). Es la clase que más penaliza el Macro-F1 debido a su solapamiento visual con `nv` y `bkl` (recall medio `0.42–0.51`, precisión `0.55–0.60`).
2. **`akiec` (queratosis actínica / Bowen, soporte = 47):** F1 medio en preentrenadas = **`0.5637`** (`cnn_bilstm`: `0.4014`). Presenta confusión frecuente con `bkl` y `bcc`.
3. **`bkl` (queratosis benigna, soporte = 157):** F1 medio en preentrenadas = **`0.6217`** (`cnn_bilstm`: `0.4936`). En `resnet50` y `cnn_bilstm`, `df` (dermatofibroma, soporte = 16, F1 medio preentrenadas = `0.6217`) también cae a `0.5621` y `0.3693` por su escaso soporte.

---

## 3. Pares de clases más confundidos (`real → predicho`, última época)

### 3.1 Mejor modelo individual (`mobilenetv3`: corrida `seed43` y ensemble de sus 3 semillas)

| Rank | Par (`real → predicho`) | `mobilenetv3 (seed43)` (casos / % clase real / % errores) | `mobilenetv3 (3 semillas)` (casos / % clase real / % errores) |
|---:|---|---|---|
| 1 | `mel → nv` | **49** / 159 (30.8% de `mel`, 19.2% err.) | `mel → nv`: **48** / 159 (30.2% de `mel`, 18.3% err.) |
| 2 | `nv → bkl` | **37** / 958 (3.9% de `nv`, 14.5% err.) | `nv → mel`: **43** / 958 (4.5% de `nv`, 16.3% err.) |
| 3 | `nv → mel` | **34** / 958 (3.5% de `nv`, 13.3% err.) | `nv → bkl`: **35** / 958 (3.7% de `nv`, 13.3% err.) |
| 4 | `bkl → nv` | **27** / 157 (17.2% de `bkl`, 10.6% err.) | `bkl → nv`: **23** / 157 (14.6% de `bkl`, 8.7% err.) |
| 5 | `mel → bkl` | **27** / 159 (17.0% de `mel`, 10.6% err.) | `mel → bkl`: **23** / 159 (14.5% de `mel`, 8.7% err.) |

### 3.2 Mejor ensemble global (`{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)`)

| Rank | Par (`real → predicho`) | Casos confundidos | Soporte de la clase real | % de la clase real | % del total de errores |
|---:|---|---:|---:|---:|---:|
| 1 | `mel → nv` | **46** | 159 | 28.93% | 20.18% |
| 2 | `mel → bkl` | **33** | 159 | 20.75% | 14.47% |
| 3 | `nv → mel` | **31** | 958 | 3.24% | 13.60% |
| 4 | `bkl → nv` | **24** | 157 | 15.29% | 10.53% |
| 5 | `nv → bkl` | **21** | 958 | 2.19% | 9.21% |

---

## 4. Brecha `train–val` por arquitectura (`last_model.keras`, 1 500 imágenes de `train` sin aumento vs `val`)

| Arquitectura | Train Acc (1500) | Val Acc | Brecha Acc | Train Bal Acc (1500) | Val Bal Acc | **Brecha Bal Acc** | Train Macro-F1 (1500) | Val Macro-F1 | **Brecha Macro-F1** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | 0.9522 ± 0.0021 | 0.8074 ± 0.0055 | +0.1449 | 0.9672 ± 0.0069 | 0.7039 ± 0.0035 | **+0.2632** | 0.9516 ± 0.0041 | 0.6951 ± 0.0079 | **+0.2565** |
| `resnet50` | 0.9889 ± 0.0017 | 0.8095 ± 0.0048 | +0.1794 | 0.9948 ± 0.0018 | 0.6557 ± 0.0103 | **+0.3391** | 0.9901 ± 0.0015 | 0.6641 ± 0.0095 | **+0.3260** |
| `mobilenetv3` | 0.9482 ± 0.0008 | 0.8176 ± 0.0045 | +0.1306 | 0.9546 ± 0.0025 | 0.7146 ± 0.0123 | **+0.2401** | 0.9397 ± 0.0045 | 0.6972 ± 0.0140 | **+0.2425** |
| `densenet121_bilstm` | 0.9942 ± 0.0008 | 0.8143 ± 0.0018 | +0.1799 | 0.9965 ± 0.0019 | 0.6606 ± 0.0103 | **+0.3359** | 0.9948 ± 0.0013 | 0.6842 ± 0.0098 | **+0.3105** |
| `cnn_bilstm` | 0.9429 ± 0.0355 | 0.7405 ± 0.0102 | +0.2024 | 0.9610 ± 0.0328 | 0.5710 ± 0.0076 | **+0.3901** | 0.9355 ± 0.0449 | 0.5643 ± 0.0151 | **+0.3712** |

---

## 5. Ensembles en validación (última época, promedio de probabilidades, IC 95% bootstrap `B=1000`)

| Ensemble | Modelos promediados | Accuracy | Balanced Acc | **Macro-F1** | **IC 95% Macro-F1** | Macro-F1 por semilla (media ± std) | Sens. MEL (`argmax`) | AUC MEL | AUC Macro OvR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| densenet121 (3 semillas) | 3 | 0.8120 | 0.7083 | **0.6994** | `[0.6514, 0.7421]` | 0.6951 ± 0.0079 | 0.4717 | 0.8945 | 0.9627 |
| resnet50 (3 semillas) | 3 | 0.8190 | 0.6793 | **0.6858** | `[0.6349, 0.7287]` | 0.6641 ± 0.0095 | 0.4340 | 0.8940 | 0.9524 |
| mobilenetv3 (3 semillas) | 3 | 0.8162 | 0.7214 | **0.6972** | `[0.6475, 0.7380]` | 0.6972 ± 0.0140 | 0.5094 | 0.8963 | 0.9575 |
| densenet121_bilstm (3 semillas) | 3 | 0.8288 | 0.6882 | **0.7146** | `[0.6636, 0.7553]` | 0.6842 ± 0.0098 | 0.4843 | 0.8896 | 0.9582 |
| cnn_bilstm (3 semillas) | 3 | 0.7533 | 0.5969 | **0.5987** | `[0.5434, 0.6458]` | 0.5643 ± 0.0151 | 0.3836 | 0.8670 | 0.9319 |
| {densenet121, mobilenetv3} (3 semillas) | 6 | 0.8323 | 0.7172 | **0.7078** | `[0.6565, 0.7511]` | 0.7047 ± 0.0078 | 0.4780 | 0.9085 | 0.9657 |
| {densenet121, mobilenetv3, densenet121_bilstm} (3 semillas) **(Mejor)** | 9 | 0.8407 | 0.7203 | **0.7296** | `[0.6833, 0.7705]` | 0.7252 ± 0.0075 | 0.4654 | 0.9083 | 0.9663 |
| Las 4 preentrenadas (3 semillas) | 12 | 0.8386 | 0.7149 | **0.7212** | `[0.6750, 0.7618]` | 0.7178 ± 0.0008 | 0.4591 | 0.9083 | 0.9662 |
| Las 5 arquitecturas (3 semillas) | 15 | 0.8407 | 0.7108 | **0.7248** | `[0.6772, 0.7658]` | 0.7236 ± 0.0053 | 0.4654 | 0.9075 | 0.9655 |

---

## 6. Test-Time Augmentation (TTA: 4 flips y 8 vistas `4 flips × rot90` sobre `last_model.keras`)

| Arquitectura / Ensemble | Configuración TTA | Accuracy | Δ Acc | Balanced Acc | Δ Bal Acc | **Macro-F1** | **Δ Macro-F1** | Sens. MEL | AUC Macro OvR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `mobilenetv3` (media 3 seeds) | Sin TTA (1 vista) | 0.8176 ± 0.0045 | — | 0.7146 ± 0.0123 | — | 0.6972 ± 0.0140 | — | 0.5073 | 0.9542 |
| `mobilenetv3` (media 3 seeds) | TTA 4 flips | 0.8160 ± 0.0013 | -0.0016 | 0.7218 ± 0.0056 | +0.0073 | 0.7050 ± 0.0051 | **+0.0079** | 0.4696 | 0.9557 |
| `mobilenetv3` (media 3 seeds) | TTA 8 vistas (4 flips × rot90) | 0.8171 ± 0.0034 | -0.0005 | 0.6773 ± 0.0049 | -0.0373 | 0.6857 ± 0.0010 | **-0.0115** | 0.4948 | 0.9583 |
| `densenet121` (media 3 seeds) | Sin TTA (1 vista) | 0.8074 ± 0.0055 | — | 0.7039 ± 0.0035 | — | 0.6951 ± 0.0079 | — | 0.4654 | 0.9586 |
| `densenet121` (media 3 seeds) | TTA 4 flips | 0.8139 ± 0.0055 | +0.0065 | 0.7067 ± 0.0104 | +0.0028 | 0.7012 ± 0.0102 | **+0.0062** | 0.4843 | 0.9596 |
| `densenet121` (media 3 seeds) | TTA 8 vistas (4 flips × rot90) | 0.8204 ± 0.0106 | +0.0130 | 0.6974 ± 0.0193 | -0.0066 | 0.7022 ± 0.0183 | **+0.0072** | 0.5178 | 0.9614 |
| `densenet121_bilstm` (media 3 seeds) | Sin TTA (1 vista) | 0.8143 ± 0.0018 | — | 0.6606 ± 0.0103 | — | 0.6842 ± 0.0098 | — | 0.4717 | 0.9542 |
| `densenet121_bilstm` (media 3 seeds) | TTA 4 flips | 0.8230 ± 0.0009 | +0.0086 | 0.6736 ± 0.0128 | +0.0130 | 0.7018 ± 0.0090 | **+0.0175** | 0.5115 | 0.9570 |
| `densenet121_bilstm` (media 3 seeds) | TTA 8 vistas (4 flips × rot90) | 0.8190 ± 0.0025 | +0.0047 | 0.6810 ± 0.0035 | +0.0204 | 0.7028 ± 0.0031 | **+0.0186** | 0.5283 | 0.9553 |
| **Ensemble `{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)`** | Sin TTA (1 vista) | 0.8407 | — | 0.7203 | — | **0.7296** | — | 0.4654 | 0.9663 |
| **Ensemble `{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)`** | TTA 4 flips | 0.8379 | -0.0028 | 0.7196 | -0.0006 | **0.7284** | **-0.0012** | 0.4780 | 0.9661 |
| **Ensemble `{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)`** | TTA 8 vistas (`4 flips × rot90`) | 0.8414 | +0.0007 | 0.7117 | -0.0085 | **0.7256** | **-0.0040** | 0.5472 | 0.9666 |

---

## 7. Frontera de MEL para el mejor ensemble (`{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)`)

### 7.1 Tabla resumida en puntos de operación objetivo (`recall MEL ∈ {0.65, 0.70, 0.80, 0.90}`)

| Recall MEL objetivo | Umbral `t` seleccionado | Recall MEL efectivo | Especificidad MEL | Precisión MEL | Accuracy global | Balanced Acc | Macro-F1 | ¿Pasa los 4 criterios del Gate? |
|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `≥ 0.65` | `0.220` | **0.6981** | 0.9135 | 0.5023 | 0.8260 | 0.7284 | **0.7330** | **PASS** |
| `≥ 0.70` | `0.210` | **0.7107** | 0.9096 | 0.4956 | 0.8239 | 0.7279 | **0.7322** | **PASS** |
| `≥ 0.80` | `0.070` | **0.8050** | 0.8215 | 0.3606 | 0.7715 | 0.7019 | **0.7082** | FAIL (acc < 0.80) |
| `≥ 0.90` | `0.015` | **0.9182** | 0.6973 | 0.2750 | 0.6904 | 0.6406 | **0.6529** | FAIL (acc < 0.80) |

### 7.2 Curva completa por umbral `t` de `0.05` a `0.60` (paso `0.01`)

| Umbral `t` | Accuracy | Balanced Acc | Macro-F1 | Recall MEL | Precisión MEL | Especificidad MEL | Gate (4 criterios) |
|---:|---:|---:|---:|---:|---:|---:|:---:|
| `0.05` | 0.7568 | 0.6867 | 0.6973 | 0.8365 | 0.3410 | 0.7980 | FAIL |
| `0.06` | 0.7624 | 0.6955 | 0.7011 | 0.8176 | 0.3495 | 0.8097 | FAIL |
| `0.07` | 0.7715 | 0.7019 | 0.7082 | 0.8050 | 0.3606 | 0.8215 | FAIL |
| `0.08` | 0.7785 | 0.7042 | 0.7109 | 0.7925 | 0.3728 | 0.8333 | FAIL |
| `0.09` | 0.7855 | 0.7072 | 0.7144 | 0.7925 | 0.3865 | 0.8428 | FAIL |
| `0.10` | 0.7855 | 0.7057 | 0.7140 | 0.7736 | 0.3856 | 0.8459 | FAIL |
| `0.11` | 0.7945 | 0.7113 | 0.7171 | 0.7673 | 0.4026 | 0.8577 | FAIL |
| `0.12` | 0.8036 | 0.7173 | 0.7231 | 0.7610 | 0.4216 | 0.8695 | **PASS** |
| `0.13` | 0.8071 | 0.7180 | 0.7241 | 0.7610 | 0.4321 | 0.8750 | **PASS** |
| `0.14` | 0.8106 | 0.7180 | 0.7246 | 0.7547 | 0.4412 | 0.8805 | **PASS** |
| `0.15` | 0.8113 | 0.7174 | 0.7217 | 0.7421 | 0.4470 | 0.8852 | **PASS** |
| `0.16` | 0.8127 | 0.7185 | 0.7231 | 0.7358 | 0.4500 | 0.8876 | **PASS** |
| `0.17` | 0.8127 | 0.7170 | 0.7221 | 0.7233 | 0.4545 | 0.8915 | **PASS** |
| `0.18` | 0.8176 | 0.7251 | 0.7282 | 0.7170 | 0.4691 | 0.8986 | **PASS** |
| `0.19` | 0.8183 | 0.7252 | 0.7288 | 0.7107 | 0.4728 | 0.9009 | **PASS** |
| `0.20` | 0.8197 | 0.7255 | 0.7293 | 0.7107 | 0.4829 | 0.9049 | **PASS** |
| `0.21` | 0.8239 | 0.7279 | 0.7322 | 0.7107 | 0.4956 | 0.9096 | **PASS** |
| `0.22` | 0.8260 | 0.7284 | 0.7330 | 0.6981 | 0.5023 | 0.9135 | **PASS** |
| `0.23` | 0.8260 | 0.7277 | 0.7327 | 0.6918 | 0.5023 | 0.9143 | **PASS** |
| `0.24` | 0.8288 | 0.7308 | 0.7326 | 0.6918 | 0.5189 | 0.9198 | **PASS** |
| `0.25` | 0.8281 | 0.7284 | 0.7310 | 0.6730 | 0.5194 | 0.9222 | **PASS** |
| `0.26` | 0.8295 | 0.7297 | 0.7324 | 0.6667 | 0.5248 | 0.9245 | **PASS** |
| `0.27` | 0.8309 | 0.7285 | 0.7313 | 0.6541 | 0.5306 | 0.9277 | **PASS** |
| `0.28` | 0.8316 | 0.7316 | 0.7339 | 0.6478 | 0.5337 | 0.9292 | FAIL |
| `0.29` | 0.8302 | 0.7290 | 0.7320 | 0.6289 | 0.5291 | 0.9300 | FAIL |
| `0.30` | 0.8309 | 0.7270 | 0.7312 | 0.6038 | 0.5333 | 0.9340 | FAIL |
| `0.31` | 0.8295 | 0.7244 | 0.7288 | 0.5849 | 0.5284 | 0.9347 | FAIL |
| `0.32` | 0.8330 | 0.7244 | 0.7301 | 0.5786 | 0.5509 | 0.9410 | FAIL |
| `0.33` | 0.8330 | 0.7237 | 0.7297 | 0.5723 | 0.5549 | 0.9426 | FAIL |
| `0.34` | 0.8344 | 0.7242 | 0.7297 | 0.5535 | 0.5641 | 0.9465 | FAIL |
| `0.35` | 0.8344 | 0.7264 | 0.7313 | 0.5472 | 0.5686 | 0.9481 | FAIL |
| `0.36` | 0.8344 | 0.7285 | 0.7328 | 0.5409 | 0.5695 | 0.9489 | FAIL |
| `0.37` | 0.8358 | 0.7266 | 0.7316 | 0.5220 | 0.5845 | 0.9536 | FAIL |
| `0.38` | 0.8379 | 0.7270 | 0.7326 | 0.5220 | 0.5971 | 0.9560 | FAIL |
| `0.39` | 0.8372 | 0.7254 | 0.7312 | 0.5094 | 0.5956 | 0.9568 | FAIL |
| `0.40` | 0.8372 | 0.7246 | 0.7306 | 0.4969 | 0.5985 | 0.9583 | FAIL |
| `0.41` | 0.8379 | 0.7240 | 0.7305 | 0.4906 | 0.6094 | 0.9607 | FAIL |
| `0.42` | 0.8393 | 0.7243 | 0.7312 | 0.4906 | 0.6190 | 0.9623 | FAIL |
| `0.43` | 0.8407 | 0.7247 | 0.7316 | 0.4780 | 0.6441 | 0.9670 | FAIL |
| `0.44` | 0.8421 | 0.7250 | 0.7323 | 0.4717 | 0.6637 | 0.9701 | FAIL |
| `0.45` | 0.8414 | 0.7241 | 0.7315 | 0.4654 | 0.6607 | 0.9701 | FAIL |
| `0.46` | 0.8414 | 0.7241 | 0.7317 | 0.4591 | 0.6697 | 0.9717 | FAIL |
| `0.47` | 0.8407 | 0.7232 | 0.7300 | 0.4528 | 0.6792 | 0.9733 | FAIL |
| `0.48` | 0.8407 | 0.7232 | 0.7300 | 0.4528 | 0.6792 | 0.9733 | FAIL |
| `0.49` | 0.8400 | 0.7223 | 0.7281 | 0.4465 | 0.6827 | 0.9741 | FAIL |
| `0.50` | 0.8407 | 0.7202 | 0.7268 | 0.4277 | 0.7010 | 0.9772 | FAIL |
| `0.51` | 0.8407 | 0.7187 | 0.7253 | 0.4151 | 0.7097 | 0.9788 | FAIL |
| `0.52` | 0.8393 | 0.7169 | 0.7202 | 0.4025 | 0.7033 | 0.9788 | FAIL |
| `0.53` | 0.8393 | 0.7169 | 0.7202 | 0.4025 | 0.7033 | 0.9788 | FAIL |
| `0.54` | 0.8407 | 0.7172 | 0.7210 | 0.4025 | 0.7191 | 0.9803 | FAIL |
| `0.55` | 0.8414 | 0.7173 | 0.7213 | 0.3962 | 0.7326 | 0.9819 | FAIL |
| `0.56` | 0.8400 | 0.7156 | 0.7192 | 0.3836 | 0.7262 | 0.9819 | FAIL |
| `0.57` | 0.8386 | 0.7138 | 0.7171 | 0.3711 | 0.7195 | 0.9819 | FAIL |
| `0.58` | 0.8393 | 0.7139 | 0.7174 | 0.3711 | 0.7284 | 0.9827 | FAIL |
| `0.59` | 0.8393 | 0.7139 | 0.7174 | 0.3711 | 0.7284 | 0.9827 | FAIL |
| `0.60` | 0.8393 | 0.7139 | 0.7170 | 0.3711 | 0.7375 | 0.9835 | FAIL |

---

## 8. Costo-beneficio por arquitectura

| Arquitectura | Receta | Parámetros totales | Parámetros entrenables | s/época (media ± std) | Tiempo/corrida (min) | Macro-F1 Últ. Época | Macro-F1 Mejor Ckpt | Balanced Acc Últ. Época | Accuracy Últ. Época |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `densenet121` | `pretrained_v1` | 7,301,703 | 7,134,407 | 12.0 ± 0.4 | 11.2 | **0.6951 ± 0.0079** | 0.7017 ± 0.0044 | 0.7039 | 0.8074 |
| `resnet50` | `pretrained_v1` | 24,114,055 | 24,007,815 | 11.7 ± 0.2 | 10.5 | **0.6641 ± 0.0095** | 0.6866 ± 0.0075 | 0.6557 | 0.8095 |
| `mobilenetv3` | `pretrained_v1` | 3,244,167 | 3,195,367 | 6.3 ± 0.5 | 5.9 | **0.6972 ± 0.0140** | 0.7094 ± 0.0166 | 0.7146 | 0.8176 |
| `densenet121_bilstm` | `pretrained_v1` | 9,301,831 | 9,134,023 | 34.3 ± 0.0 | 31.6 | **0.6842 ± 0.0098** | 0.7009 ± 0.0055 | 0.6606 | 0.8143 |
| `cnn_bilstm` | `scratch_v1` | 2,982,343 | 2,980,871 | 18.2 ± 0.0 | 23.8 | **0.5643 ± 0.0151** | 0.5933 ± 0.0047 | 0.5710 | 0.7405 |

---

## 9. Tendencia al final del entrenamiento (`val_macro_f1` suavizada con ventana 5, últimas 10 épocas)

### 9.1 Resumen por arquitectura (media de las 3 semillas)

| Arquitectura | Fase analizada | Pendiente últ. 10 ép. (Δ/época) | Cambio neto últ. 10 ép. (suavizado) | Época del máximo (crudo / suavizado) | Mejor `val_macro_f1` (media) | `val_macro_f1` final (media) | Diagnóstico de convergencia |
|---|---|---:|---:|---:|---:|---:|---|
| `densenet121` | Fase 2 (40 ép.) | `+0.0006` | `+0.0058` | 29.3 / 36.3 (de 40) | 0.7018 | 0.6951 | **En meseta (convergido)** |
| `resnet50` | Fase 2 (40 ép.) | `+0.0000` | `-0.0008` | 25.0 / 27.3 (de 38) | 0.6875 | 0.6641 | **En meseta (convergido)** |
| `mobilenetv3` | Fase 2 (40 ép.) | `-0.0002` | `-0.0003` | 29.7 / 35.3 (de 40) | 0.7092 | 0.6972 | **En meseta (convergido)** |
| `densenet121_bilstm` | Fase 2 (40 ép.) | `+0.0012` | `+0.0098` | 36.0 / 37.7 (de 40) | 0.7007 | 0.6842 | **Seguía mejorando** |
| `cnn_bilstm` | Scratch (hasta 100 ép.) | `+0.0017` | `+0.0095` | 60.3 / 68.7 (de 78) | 0.5933 | 0.5643 | **Seguía mejorando** |

### 9.2 Detalle por corrida (`seed42`, `seed43`, `seed44`)

| Arquitectura | Seed | Fase | Pendiente últ. 10 ép. | Δ últ. 10 ép. (suav.) | Mejor época (crudo) | Mejor `val_macro_f1` | Final `val_macro_f1` | Estado |
|---|---:|---|---:|---:|---:|---:|---:|---|
| `densenet121` | 42 | Fase 2 (40 ép.) | `+0.0008` | `+0.0089` | 34/40 | 0.7049 | 0.7048 | En meseta (convergido) |
| `densenet121` | 43 | Fase 2 (40 ép.) | `+0.0015` | `+0.0120` | 36/40 | 0.7075 | 0.6950 | Seguía mejorando |
| `densenet121` | 44 | Fase 2 (40 ép.) | `-0.0004` | `-0.0034` | 18/40 | 0.6930 | 0.6854 | En meseta (convergido) |
| `resnet50` | 42 | Fase 2 (40 ép.) | `-0.0012` | `-0.0077` | 31/40 | 0.6894 | 0.6592 | En descenso (sobreajuste leve) |
| `resnet50` | 43 | Fase 2 (40 ép.) | `+0.0005` | `+0.0022` | 23/38 | 0.6791 | 0.6557 | En meseta (convergido) |
| `resnet50` | 44 | Fase 2 (40 ép.) | `+0.0008` | `+0.0031` | 21/36 | 0.6941 | 0.6774 | En meseta (convergido) |
| `mobilenetv3` | 42 | Fase 2 (40 ép.) | `-0.0004` | `-0.0022` | 30/40 | 0.6993 | 0.6884 | En meseta (convergido) |
| `mobilenetv3` | 43 | Fase 2 (40 ép.) | `-0.0005` | `+0.0015` | 31/40 | 0.7328 | 0.7169 | En meseta (convergido) |
| `mobilenetv3` | 44 | Fase 2 (40 ép.) | `+0.0002` | `-0.0000` | 28/40 | 0.6954 | 0.6863 | En meseta (convergido) |
| `densenet121_bilstm` | 42 | Fase 2 (40 ép.) | `+0.0005` | `+0.0047` | 34/40 | 0.6931 | 0.6727 | En meseta (convergido) |
| `densenet121_bilstm` | 43 | Fase 2 (40 ép.) | `+0.0028` | `+0.0242` | 37/40 | 0.7053 | 0.6966 | Seguía mejorando |
| `densenet121_bilstm` | 44 | Fase 2 (40 ép.) | `+0.0002` | `+0.0006` | 37/40 | 0.7037 | 0.6834 | En meseta (convergido) |
| `cnn_bilstm` | 42 | Scratch (52 ép.) | `+0.0029` | `+0.0177` | 32/52 | 0.5941 | 0.5546 | Seguía mejorando |
| `cnn_bilstm` | 43 | Scratch (84 ép.) | `+0.0022` | `+0.0101` | 64/84 | 0.5871 | 0.5528 | Seguía mejorando |
| `cnn_bilstm` | 44 | Scratch (100 ép.) | `+0.0001` | `+0.0007` | 85/100 | 0.5987 | 0.5856 | En meseta (convergido) |

---

## Conclusiones

1. **Causa del Gate `(0/3)` en modelos individuales:** Las 4 preentrenadas cumplen `accuracy >= 0.80`, `balanced_acc >= 0.65` y `macro_f1 >= 0.65`, pero bajo `argmax` fallan `mel_recall >= 0.65` (`0.42–0.51`) por confusión `mel → nv/bkl`.
2. **Clases limitantes y confusiones:** Las 3 clases que más restan Macro-F1 son `mel` (`F1=0.5136`), `akiec` (`F1=0.5637`) y `bkl` (`F1=0.6217`); los pares `mel → nv`, `bkl → nv` y `nv → mel` concentran más del 45% del error total.
3. **Brecha `train–val`:** Existe sobreajuste moderado-alto en las preentrenadas (`Δ Macro-F1` de `+0.2565` en `densenet121`, `+0.2425` en `mobilenetv3`, `+0.3105` en `densenet121_bilstm` y `+0.3260` en `resnet50`), mientras que `cnn_bilstm` subajusta (`Val Macro-F1 = 0.5643`).
4. **Costo-beneficio individual:** `mobilenetv3` es el mejor modelo individual y el más eficiente (`3.24M` params, `6.3 s/época`, `Macro-F1 = 0.6972 ± 0.0140` en última época y `0.7094 ± 0.0166` en mejor ckpt), superando a `densenet121` (`0.6951`, `12.0 s/ép`) y `densenet121_bilstm` (`0.6842`, `34.3 s/ép`).
5. **Mejor ensemble:** `{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)` alcanza **`Macro-F1 = 0.7296`** (IC 95% `[0.6833, 0.7705]`), `accuracy = 0.8407`, `balanced_acc = 0.7203` y `AUC macro = 0.9663` (`+0.0324` sobre `mobilenetv3`).
6. **Efecto del TTA:** En modelos individuales TTA-4 mejora consistentemente el `Macro-F1` (`+0.0079` en `mobilenetv3`, `+0.0062` en `densenet121` y `+0.0175` en `densenet121_bilstm`; TTA-8 aporta `+0.0186` en `densenet121_bilstm`), mientras que en el ensemble de 9 modelos la ganancia ya está absorbida (`-0.0012` con TTA-4 y `-0.0040` con TTA-8).
7. **Frontera de MEL y cumplimiento del Gate:** En `{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)`, fijar `t = 0.22` **cumple simultáneamente los 4 criterios del Gate en validación** (`accuracy = 0.8260 >= 0.80`, `balanced_acc = 0.7284 >= 0.65`, `Macro-F1 = 0.7330 >= 0.65`, `mel_recall = 0.6981 >= 0.65`, `especificidad MEL = 0.9135`).
8. **Trade-off clínico en alta sensibilidad:** En el mismo ensemble, exigir `mel_recall >= 0.70` (`t=0.21`) mantiene `accuracy = 0.8239` y `Macro-F1 = 0.7322` (**también pasa el Gate**); para `mel_recall >= 0.80` (`t=0.07`) `accuracy = 0.7715` (`spec=0.8215`), y para `0.90` (`t=0.015`) `accuracy = 0.6904` (`spec=0.6973`).
9. **Convergencia al final del entrenamiento:** En las últimas 10 épocas `densenet121`, `resnet50` y `mobilenetv3` ya están en meseta (`pendiente ≈ +0.0006` a `-0.0002`/época, con picos entre las épocas 25 y 36 de 40), por lo que añadir más épocas sin regularización adicional solo amplía la brecha `train–val`.
10. **Recomendación justificada:** Dado que el ensemble `{densenet121, mobilenetv3, densenet121_bilstm} (3 semillas)` con `t ∈ [0.12, 0.27]` ya supera los 4 umbrales del Gate en validación (óptimo `t = 0.22`: `Macro-F1 = 0.7330`, `acc = 0.8260`, `mel_recall = 0.6981`), si se realiza un experimento de entrenamiento adicional debe ser **regularización anti-overfitting sobre `{densenet121, mobilenetv3}`** (`label_smoothing=0.05` + `AdamW weight_decay=1e-4` o `MixUp/CutMix` suave) para reducir la brecha `train–val` (`+0.24` a `+0.26` en Macro-F1) y elevar el F1 de `mel` (`0.5136`) y `akiec` (`0.5637`).
