# Fase E2 — Selección del mejor modelo individual y evaluación final en test (`main_v2`, 384 px)

- **Commit evaluado:** `28aec4d` · **Tag:** `suite-main-v2-frozen` (`28aec4d`)
- **Fecha de la evaluación en test:** 2026-11-04 · **Preregistro:** 2026-11-04 (`docs/resultados/fase_e2/preregistro.json`)
- **Split:** protocolo B, `ham10000_grouped_seed42.csv` (SHA-256 `6fe64fac8a2a80c1…`), test `N = 1,431`; el loader de 384 px construye 1,431 rutas, el mismo conjunto de imágenes que el CSV (en el orden del loader, que difiere del orden de filas del CSV).
- **Modelos:** receta `pretrained_v2`, 384×384, `last_model.keras`, sin TTA. Sin ensembles ni promedio de semillas.
- **Repetición forzada:** no.

> **Segundo y último uso del test B.** El primero fue la Fase E de `main_v1` (27-oct-2026, tag `suite-main-v1-frozen`). Motivo: los modelos individuales a 224 px dieron 0.62–0.65 de Macro-F1 en test, y el cribado a 384 px mostró una mejora clara en val. Toda la selección (arquitectura, semilla, temperatura y umbrales) se fijó solo en val y quedó congelada en el tag antes de abrir test. **El resultado de test no cambia la selección.**

## Resumen

- **Arquitectura seleccionada (val):** MobileNetV3; δ = 0.0112; empatada con EfficientNetV2-S y elegida por AUC MEL. Con Macro-F1 puro habría ganado EfficientNetV2-S.
- **Modelo desplegable:** `mobilenetv3/seed44` (semilla mediana), T = 3.2933.
- **Test, `argmax`:** Macro-F1 0.6473 [0.5852, 0.6953], balanced acc 0.6172, accuracy 0.8176, AUC MEL 0.9027, sensibilidad MEL 0.5094.
- **Test, punto equilibrado (t = 0.20):** sensibilidad MEL 0.7233, especificidad 0.8962, accuracy 0.7987, Macro-F1 0.6405.
- **Gate en test (4 criterios):** `argmax` 1/4; Equilibrado 1/4; Alta sensibilidad 1/4; Youden 1/4. No se alcanza en ningún punto: balanced accuracy y Macro-F1 quedan por debajo de 0.65.
- **Frente a 224 px (individuales, test, `argmax`):** Macro-F1 medio de MobileNetV3 a 384 px 0.6575, frente a 0.4917–0.6318 de las 5 arquitecturas a 224 px. La caída val→test de Macro-F1 a 384 px es de 0.08–0.10.

## 1. Criterio de selección

| Métrica | Papel | Motivo |
|---|---|---|
| **Macro-F1** | Principal | Pesa igual las 7 clases, así que las minoritarias cuentan lo mismo que `nv`. |
| **AUC MEL** | Desempate clínico | Mide la separación del melanoma sin depender del umbral. |
| Balanced accuracy | Referencia | Métrica oficial del ISIC 2018 Task 3 (Codella et al., 2019). |
| Accuracy y Weighted-F1 | Referencia | Las domina `nv` (67% del dataset). |

Regla (§2.2 de la adenda): (a) media y desviación (ddof=1) de Macro-F1 entre las 3 semillas; (b) margen de empate **δ = √(media de las varianzas entre semillas)**; (c) filtro 1: se descarta la arquitectura con brecha media accuracy − Macro-F1 > 0.15; (d) filtro 2: empatan con la mejor las no descartadas a ≤ δ; (e) desempate por mayor AUC MEL medio y, si la diferencia entre las dos primeras es < 0.005, por menos parámetros. Modelo desplegable: la semilla con el Macro-F1 **mediano** de la ganadora.

## 2. Cribado (val, semilla 42, 384 px, `val_last_probs.npy`, `argmax`)

| Modelo | Parámetros | s/época | Accuracy | Balanced acc | Macro-F1 | Weighted-F1 | Sens. MEL | AUC MEL | Estado |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| MobileNetV3 | 3,244,167 | 28.3 | 0.8484 | 0.7537 | **0.7565** | 0.8434 | 0.4780 | 0.9008 | pasa a semillas 43/44 |
| EfficientNetV2-S | 20,661,095 | 34.7 | 0.8463 | 0.7491 | **0.7485** | 0.8425 | 0.4906 | 0.8804 | pasa a semillas 43/44 |
| DenseNet121 | 7,301,703 | 35.3 | 0.8344 | 0.7261 | **0.7333** | 0.8327 | 0.5535 | 0.9050 | pasa a semillas 43/44 |
| ConvNeXt-Tiny | 28,018,791 | 37.0 | 0.8239 | 0.7436 | **0.7289** | 0.8236 | 0.4843 | 0.8985 | descartado |

ConvNeXt-Tiny quedó último en Macro-F1 de última época, con la mayor cantidad de parámetros (28.0 M) y el mayor tiempo por época, por lo que no se entrenó con las semillas 43 y 44. Solo aparece en esta tabla.

## 3. Selección de arquitectura (val re-predicho, 3 semillas, `argmax`)

Verificación de val (§2.1): las 9 corridas se re-predijeron con `predict_last_model_on_split` (la misma función usada en test). `argmax` coincidente con `val_last_probs.npy` ≥ 1,429 / 1,431 en todas (umbral 1,428), etiquetas en el mismo orden; |ΔMacro-F1| máx. = 0.0003, Δmax de probabilidad = 2.59e-02 (informativos).

| Arquitectura | Macro-F1 | Balanced acc | Accuracy | Weighted-F1 | AUC MEL | Brecha acc − Macro-F1 | Parámetros | s/época | Resultado |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| EfficientNetV2-S | **0.7477 ± 0.0030** | 0.7501 ± 0.0074 | 0.8414 ± 0.0046 | 0.8391 ± 0.0032 | 0.8856 ± 0.0057 | 0.0937 | 20,661,095 | 31.3 | empatada |
| MobileNetV3 | **0.7379 ± 0.0170** | 0.7373 ± 0.0146 | 0.8428 ± 0.0053 | 0.8386 ± 0.0048 | 0.9006 ± 0.0005 | 0.1049 | 3,244,167 | 25.0 | **ganadora** |
| DenseNet121 | **0.7290 ± 0.0088** | 0.7296 ± 0.0117 | 0.8304 ± 0.0034 | 0.8305 ± 0.0027 | 0.9055 ± 0.0023 | 0.1014 | 7,301,703 | 31.3 | fuera del margen |

- **δ = 0.0112**. Mejor media: EfficientNetV2-S. Descartadas por brecha: ninguna.
- **Empatadas (≤ δ):** EfficientNetV2-S, MobileNetV3.
- **Desempate:** diferencia de AUC MEL entre las dos primeras = 0.0150 (≥ 0.005 → mayor AUC MEL).
- **Ganadora:** **MobileNetV3** (`mayor_auc_mel`).
- El s/época de las semillas 43/44 varía mucho entre corridas de la misma arquitectura (carga de la máquina), así que es solo indicativo.

### 3.1 Modelo desplegable

Macro-F1 en val de MobileNetV3 por semilla: 42: 0.7565, 43: 0.7233, 44: 0.7339. Semilla mediana → **mobilenetv3/seed44**, temperatura **T = 3.2933**.

## 4. Análisis de sensibilidad de la regla (informativo, no cambia la selección)

| Regla | Filtro de brecha | Margen | Empatadas | Ganadora |
|---|:---:|---:|---|---|
| Macro-F1 puro (sin margen) | no | 0.0000 | EfficientNetV2-S | **EfficientNetV2-S** |
| Margen δ (regla preregistrada) | sí | 0.0112 | EfficientNetV2-S, MobileNetV3 | **MobileNetV3** |
| Margen fijo 0.02 | sí | 0.0200 | EfficientNetV2-S, MobileNetV3, DenseNet121 | **MobileNetV3** |

## 5. Comparación en test: individuales a 384 px frente a 224 px (`argmax`, media ± desviación ddof=1, 3 semillas)

Las filas de 224 px son las corridas individuales de la Fase E de `main_v1` (`last_model.keras`, sin TTA), recalculadas leyendo sus probabilidades guardadas. Las medias de test coinciden con `fase_e_test.md` §3.2; allí la desviación es poblacional (ddof=0) y aquí muestral (ddof=1). La AUC MEL es sin calibrar en todas las filas.

| Modelo | Res. | Macro-F1 val | Macro-F1 test | Δ | Bal. acc val | Bal. acc test | Δ | AUC MEL val | AUC MEL test | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **MobileNetV3** | 384 | 0.7379 ± 0.0170 | 0.6575 ± 0.0088 | -0.0804 | 0.7373 ± 0.0146 | 0.6272 ± 0.0088 | -0.1101 | 0.9006 ± 0.0005 | 0.9004 ± 0.0062 | -0.0002 |
| EfficientNetV2-S | 384 | 0.7477 ± 0.0030 | 0.6491 ± 0.0070 | -0.0986 | 0.7501 ± 0.0074 | 0.6223 ± 0.0138 | -0.1278 | 0.8856 ± 0.0057 | 0.9062 ± 0.0056 | +0.0206 |
| DenseNet121 | 384 | 0.7290 ± 0.0088 | 0.6486 ± 0.0088 | -0.0804 | 0.7296 ± 0.0117 | 0.6218 ± 0.0105 | -0.1078 | 0.9055 ± 0.0023 | 0.9080 ± 0.0013 | +0.0025 |
| DenseNet121 | 224 | 0.6951 ± 0.0097 | 0.6291 ± 0.0069 | -0.0660 | 0.7039 ± 0.0043 | 0.6129 ± 0.0057 | -0.0910 | 0.8859 ± 0.0056 | 0.8826 ± 0.0058 | -0.0033 |
| ResNet50 | 224 | 0.6641 ± 0.0117 | 0.6318 ± 0.0180 | -0.0323 | 0.6557 ± 0.0126 | 0.5996 ± 0.0135 | -0.0561 | 0.8792 ± 0.0062 | 0.8893 ± 0.0092 | +0.0101 |
| MobileNetV3 | 224 | 0.6969 ± 0.0168 | 0.6177 ± 0.0050 | -0.0792 | 0.7142 ± 0.0147 | 0.5997 ± 0.0096 | -0.1145 | 0.8890 ± 0.0028 | 0.8812 ± 0.0060 | -0.0078 |
| DenseNet121-BiLSTM | 224 | 0.6845 ± 0.0124 | 0.6226 ± 0.0235 | -0.0619 | 0.6609 ± 0.0131 | 0.5748 ± 0.0122 | -0.0861 | 0.8803 ± 0.0031 | 0.8983 ± 0.0023 | +0.0180 |
| CNN-BiLSTM | 224 | 0.5643 ± 0.0184 | 0.4917 ± 0.0168 | -0.0726 | 0.5710 ± 0.0093 | 0.4832 ± 0.0094 | -0.0878 | 0.8559 ± 0.0052 | 0.8584 ± 0.0012 | +0.0025 |

| Modelo | Res. | Accuracy val | Accuracy test | Weighted-F1 test | Sens. MEL test | Esp. MEL test | AUC macro test |
|---|---:|---:|---:|---:|---:|---:|---:|
| MobileNetV3 | 384 | 0.8428 ± 0.0053 | 0.8220 ± 0.0038 | 0.8184 ± 0.0035 | 0.5136 ± 0.0254 | 0.9586 ± 0.0032 | 0.9456 ± 0.0023 |
| EfficientNetV2-S | 384 | 0.8414 ± 0.0046 | 0.8202 ± 0.0022 | 0.8179 ± 0.0032 | 0.5660 ± 0.0619 | 0.9473 ± 0.0036 | 0.9518 ± 0.0018 |
| DenseNet121 | 384 | 0.8304 ± 0.0034 | 0.8176 ± 0.0057 | 0.8152 ± 0.0037 | 0.5472 ± 0.0218 | 0.9447 ± 0.0084 | 0.9456 ± 0.0012 |
| DenseNet121 | 224 | 0.8074 ± 0.0067 | 0.7952 ± 0.0028 | 0.7954 ± 0.0027 | 0.4822 ± 0.0317 | 0.9439 ± 0.0047 | 0.9344 ± 0.0037 |
| ResNet50 | 224 | 0.8095 ± 0.0058 | 0.7978 ± 0.0097 | 0.7939 ± 0.0099 | 0.4403 ± 0.0475 | 0.9578 ± 0.0071 | 0.9250 ± 0.0036 |
| MobileNetV3 | 224 | 0.8171 ± 0.0052 | 0.7911 ± 0.0048 | 0.7880 ± 0.0043 | 0.4486 ± 0.0036 | 0.9539 ± 0.0087 | 0.9283 ± 0.0007 |
| DenseNet121-BiLSTM | 224 | 0.8146 ± 0.0021 | 0.8104 ± 0.0069 | 0.8031 ± 0.0056 | 0.5010 ± 0.0508 | 0.9486 ± 0.0093 | 0.9406 ± 0.0029 |
| CNN-BiLSTM | 224 | 0.7405 ± 0.0125 | 0.7263 ± 0.0129 | 0.7292 ± 0.0088 | 0.3816 ± 0.0472 | 0.9421 ± 0.0059 | 0.9102 ± 0.0046 |

### 5.1 Las 3 arquitecturas a 384 px en los puntos de operación (test, media ± desviación, cada semilla con su T y su t)

| Arquitectura | Punto | Accuracy | Balanced acc | Macro-F1 | Sens. MEL | Esp. MEL | Prec. MEL |
|---|---|---:|---:|---:|---:|---:|---:|
| MobileNetV3 | `argmax` | 0.8220 ± 0.0038 | 0.6272 ± 0.0088 | 0.6575 ± 0.0088 | 0.5136 ± 0.0254 | 0.9586 ± 0.0032 | 0.6081 ± 0.0189 |
| MobileNetV3 | Equilibrado | 0.7966 ± 0.0055 | 0.6279 ± 0.0139 | 0.6478 ± 0.0099 | 0.7358 ± 0.0274 | 0.8907 ± 0.0048 | 0.4571 ± 0.0118 |
| MobileNetV3 | Alta sensibilidad | 0.7568 ± 0.0014 | 0.6066 ± 0.0064 | 0.6221 ± 0.0019 | 0.8197 ± 0.0310 | 0.8231 ± 0.0110 | 0.3670 ± 0.0076 |
| MobileNetV3 | Youden | 0.7400 ± 0.0315 | 0.5963 ± 0.0245 | 0.6097 ± 0.0270 | 0.8344 ± 0.0262 | 0.7982 ± 0.0389 | 0.3441 ± 0.0384 |
| EfficientNetV2-S | `argmax` | 0.8202 ± 0.0022 | 0.6223 ± 0.0138 | 0.6491 ± 0.0070 | 0.5660 ± 0.0619 | 0.9473 ± 0.0036 | 0.5726 ± 0.0162 |
| EfficientNetV2-S | Equilibrado | 0.7894 ± 0.0050 | 0.6145 ± 0.0057 | 0.6338 ± 0.0036 | 0.7379 ± 0.0504 | 0.8740 ± 0.0146 | 0.4234 ± 0.0171 |
| EfficientNetV2-S | Alta sensibilidad | 0.7095 ± 0.0263 | 0.5752 ± 0.0080 | 0.5879 ± 0.0132 | 0.8994 ± 0.0166 | 0.7429 ± 0.0335 | 0.3058 ± 0.0258 |
| EfficientNetV2-S | Youden | 0.7261 ± 0.0236 | 0.5856 ± 0.0116 | 0.6002 ± 0.0126 | 0.8889 ± 0.0145 | 0.7662 ± 0.0264 | 0.3235 ± 0.0271 |
| DenseNet121 | `argmax` | 0.8176 ± 0.0057 | 0.6218 ± 0.0105 | 0.6486 ± 0.0088 | 0.5472 ± 0.0218 | 0.9447 ± 0.0084 | 0.5546 ± 0.0281 |
| DenseNet121 | Equilibrado | 0.8015 ± 0.0158 | 0.6258 ± 0.0051 | 0.6452 ± 0.0128 | 0.6247 ± 0.0786 | 0.9133 ± 0.0294 | 0.4838 ± 0.0646 |
| DenseNet121 | Alta sensibilidad | 0.7272 ± 0.0137 | 0.6146 ± 0.0023 | 0.6212 ± 0.0060 | 0.8595 ± 0.0238 | 0.7778 ± 0.0189 | 0.3265 ± 0.0127 |
| DenseNet121 | Youden | 0.7046 ± 0.0260 | 0.6021 ± 0.0072 | 0.6072 ± 0.0124 | 0.9036 ± 0.0363 | 0.7419 ± 0.0338 | 0.3057 ± 0.0207 |

## 6. Modelo seleccionado y desplegable: MobileNetV3, semilla 44, T = 3.2933

### 6.1 Puntos de operación preregistrados (fijados en val calibrado)

| Punto | Umbral `t` | Regla en val | Nota |
|---|---:|---|---|
| Equilibrado | 0.20 | intervalo contiguo que cumple el gate; punto medio | intervalo [0.15, 0.25] (11 puntos) |
| Alta sensibilidad | 0.11 | t más alto con sens. MEL ≥ 0.80 | alcanzado |
| Youden | 0.114 | max J (rejilla 0.001) | J val = 0.6517 |

### 6.2 Métricas en test con IC 95% (bootstrap, 1000 remuestreos, semilla 42)

| Métrica | `argmax` | Equilibrado (t = 0.20) | Alta sensibilidad (t = 0.11) | Youden (t = 0.114) |
|---|---:|---:|---:|---:|
| Accuracy | 0.8176 [0.7980, 0.8372] | 0.7987 [0.7778, 0.8197] | 0.7554 [0.7323, 0.7778] | 0.7582 [0.7352, 0.7799] |
| Balanced acc | 0.6172 [0.5612, 0.6748] | 0.6177 [0.5623, 0.6743] | 0.6001 [0.5441, 0.6575] | 0.6045 [0.5491, 0.6621] |
| Macro-F1 | 0.6473 [0.5852, 0.6953] | 0.6405 [0.5800, 0.6900] | 0.6200 [0.5606, 0.6724] | 0.6243 [0.5618, 0.6762] |
| Weighted-F1 | 0.8144 [0.7945, 0.8346] | 0.8050 [0.7847, 0.8260] | 0.7735 [0.7522, 0.7939] | 0.7759 [0.7541, 0.7965] |
| Sensibilidad MEL | 0.5094 [0.4387, 0.5817] | 0.7233 [0.6516, 0.7888] | 0.8050 [0.7456, 0.8644] | 0.8050 [0.7456, 0.8644] |
| Especificidad MEL | 0.9552 [0.9448, 0.9664] | 0.8962 [0.8800, 0.9136] | 0.8231 [0.8029, 0.8452] | 0.8270 [0.8073, 0.8491] |
| Precisión MEL | 0.5870 | 0.4656 | 0.3626 | 0.3678 |
| AUC MEL | 0.9027 [0.8793, 0.9242] | 0.9027 [0.8793, 0.9242] | 0.9027 [0.8793, 0.9242] | 0.9027 [0.8793, 0.9242] |
| AUC MEL sin calibrar (sin IC) | 0.9015 | 0.9015 | 0.9015 | 0.9015 |
| AUC macro (OvR) | 0.9432 | 0.9432 | 0.9432 | 0.9432 |

Las métricas se calculan sobre las probabilidades calibradas (T del preregistro); la AUC MEL calibrada es la del modelo desplegado y la AUC sin calibrar se muestra como referencia (ver sección 8).

Val (mismo modelo, val re-predicho y calibrado) como referencia:

| Métrica | `argmax` | Equilibrado | Alta sensibilidad | Youden |
|---|---:|---:|---:|---:|
| Accuracy | 0.8421 | 0.8253 | 0.7750 | 0.7792 |
| Balanced acc | 0.7324 | 0.7337 | 0.7163 | 0.7180 |
| Macro-F1 | 0.7339 | 0.7277 | 0.7025 | 0.7044 |
| Weighted-F1 | 0.8387 | 0.8306 | 0.7929 | 0.7961 |
| Sensibilidad MEL | 0.5094 | 0.7170 | 0.8113 | 0.8113 |
| Especificidad MEL | 0.9678 | 0.9151 | 0.8349 | 0.8404 |
| Precisión MEL | 0.6639 | 0.5135 | 0.3805 | 0.3886 |

### 6.3 Gate en test, criterio por criterio

| Criterio | Umbral | `argmax` | Equilibrado | Alta sensibilidad | Youden |
|---|---:|:---:|:---:|:---:|:---:|
| Accuracy | ≥ 0.80 | 0.8176 ✓ | 0.7987 ✗ | 0.7554 ✗ | 0.7582 ✗ |
| Balanced acc | ≥ 0.65 | 0.6172 ✗ | 0.6177 ✗ | 0.6001 ✗ | 0.6045 ✗ |
| Macro-F1 | ≥ 0.65 | 0.6473 ✗ | 0.6405 ✗ | 0.6200 ✗ | 0.6243 ✗ |
| Sensibilidad MEL | ≥ 0.65 | 0.5094 ✗ | 0.7233 ✓ | 0.8050 ✓ | 0.8050 ✓ |
| **Gate completo** | | **✗** | **✗** | **✗** | **✗** |

### 6.4 F1 por clase en test

| Clase | Soporte test | `argmax` | Equilibrado | Alta sensibilidad | Youden |
|---|---:|---:|---:|---:|---:|
| `akiec` | 46 | 0.5542 | 0.4872 | 0.4595 | 0.4800 |
| `bcc` | 74 | 0.6250 | 0.6338 | 0.6475 | 0.6475 |
| `bkl` | 157 | 0.6627 | 0.6472 | 0.5936 | 0.5965 |
| `df` | 17 | 0.4828 | 0.5000 | 0.5185 | 0.5185 |
| `mel` | 159 | 0.5455 | 0.5665 | 0.5000 | 0.5049 |
| `nv` | 958 | 0.9184 | 0.9056 | 0.8783 | 0.8796 |
| `vasc` | 20 | 0.7429 | 0.7429 | 0.7429 | 0.7429 |

### 6.5 Matrices de confusión en test

**Conteos — `argmax`**

| Real \ Predicho | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **23** | 5 | 10 | 0 | 3 | 5 | 0 |
| `bcc` | 2 | **45** | 12 | 2 | 0 | 11 | 2 |
| `bkl` | 6 | 5 | **112** | 1 | 16 | 17 | 0 |
| `df` | 3 | 4 | 1 | **7** | 0 | 2 | 0 |
| `mel` | 3 | 3 | 21 | 1 | **81** | 50 | 0 |
| `nv` | 0 | 5 | 25 | 1 | 38 | **889** | 0 |
| `vasc` | 0 | 3 | 0 | 0 | 0 | 4 | **13** |

**Normalizada por fila (recall) — `argmax`**

| Real \ Predicho | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **0.500** | 0.109 | 0.217 | 0.000 | 0.065 | 0.109 | 0.000 |
| `bcc` | 0.027 | **0.608** | 0.162 | 0.027 | 0.000 | 0.149 | 0.027 |
| `bkl` | 0.038 | 0.032 | **0.713** | 0.006 | 0.102 | 0.108 | 0.000 |
| `df` | 0.176 | 0.235 | 0.059 | **0.412** | 0.000 | 0.118 | 0.000 |
| `mel` | 0.019 | 0.019 | 0.132 | 0.006 | **0.509** | 0.314 | 0.000 |
| `nv` | 0.000 | 0.005 | 0.026 | 0.001 | 0.040 | **0.928** | 0.000 |
| `vasc` | 0.000 | 0.150 | 0.000 | 0.000 | 0.000 | 0.200 | **0.650** |

**Conteos — Equilibrado (t = 0.20)**

| Real \ Predicho | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **19** | 5 | 8 | 0 | 9 | 5 | 0 |
| `bcc` | 2 | **45** | 11 | 2 | 3 | 9 | 2 |
| `bkl` | 5 | 5 | **100** | 1 | 33 | 13 | 0 |
| `df` | 3 | 4 | 1 | **7** | 0 | 2 | 0 |
| `mel` | 3 | 2 | 10 | 0 | **115** | 29 | 0 |
| `nv` | 0 | 4 | 22 | 1 | 87 | **844** | 0 |
| `vasc` | 0 | 3 | 0 | 0 | 0 | 4 | **13** |

**Normalizada por fila (recall) — Equilibrado**

| Real \ Predicho | `akiec` | `bcc` | `bkl` | `df` | `mel` | `nv` | `vasc` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `akiec` | **0.413** | 0.109 | 0.174 | 0.000 | 0.196 | 0.109 | 0.000 |
| `bcc` | 0.027 | **0.608** | 0.149 | 0.027 | 0.041 | 0.122 | 0.027 |
| `bkl` | 0.032 | 0.032 | **0.637** | 0.006 | 0.210 | 0.083 | 0.000 |
| `df` | 0.176 | 0.235 | 0.059 | **0.412** | 0.000 | 0.118 | 0.000 |
| `mel` | 0.019 | 0.013 | 0.063 | 0.000 | **0.723** | 0.182 | 0.000 |
| `nv` | 0.000 | 0.004 | 0.023 | 0.001 | 0.091 | **0.881** | 0.000 |
| `vasc` | 0.000 | 0.150 | 0.000 | 0.000 | 0.000 | 0.200 | **0.650** |

Las matrices de los cuatro modos están en `docs/resultados/fase_e2/deployable_test_cm_*.csv`.

## 7. Curva ROC de MEL del modelo desplegable (test)

![ROC MEL en test con los tres puntos de operación](fase_e2/roc_mel.png)

## 8. Temperaturas por corrida (ajustadas en val re-predicho)

| Corrida | T | NLL val antes | NLL val después | `argmax` sin cambios | ΔAUC MEL val (cal − raw) |
|---|---:|---:|---:|---:|---:|
| `mobilenetv3/seed42` | 3.3059 | 0.8317 | 0.4410 | 1,431/1,431 | -0.00267 |
| `mobilenetv3/seed43` | 3.3593 | 0.8695 | 0.4509 | 1,431/1,431 | -0.00307 |
| `mobilenetv3/seed44` | 3.2933 | 0.8495 | 0.4482 | 1,431/1,431 | -0.00350 |
| `efficientnetv2s/seed42` | 3.7321 | 1.0512 | 0.4546 | 1,431/1,431 | -0.00438 |
| `efficientnetv2s/seed43` | 3.6210 | 1.0330 | 0.4576 | 1,431/1,431 | -0.00182 |
| `efficientnetv2s/seed44` | 3.7579 | 1.0303 | 0.4450 | 1,431/1,431 | -0.00247 |
| `densenet121/seed42` | 2.7357 | 0.7104 | 0.4433 | 1,431/1,431 | -0.00368 |
| `densenet121/seed43` | 2.8260 | 0.7589 | 0.4554 | 1,431/1,431 | -0.00338 |
| `densenet121/seed44` | 2.5755 | 0.6966 | 0.4520 | 1,431/1,431 | -0.00493 |

La temperatura no cambia el `argmax` (dividir los logits por T > 0 conserva el orden dentro de cada imagen). Con 7 clases, la AUC MEL puede variar ligeramente: p_mel calibrada = p_mel^(1/T) / Σ_c p_c^(1/T) no es una función monótona de p_mel entre imágenes, porque el denominador depende de las otras clases. La variación observada se registra en la última columna. En el caso binario la AUC es exactamente invariante.

## 9. Limitaciones

- **Segundo uso del test B.** El test ya se había abierto en la Fase E de `main_v1`. Aunque esta selección se hizo solo en val, la decisión de explorar 384 px se tomó después de conocer el resultado a 224 px en test, así que estas cifras no son una estimación totalmente ciega.
- **Una sola partición agrupada** (`ham10000_grouped_seed42.csv`): la variabilidad por partición no está medida; las desviaciones solo reflejan la semilla de entrenamiento.
- **Clases con pocos casos en test:** `df` (17), `vasc` (20) y `akiec` (46). Un solo acierto o error mueve el F1 de esas clases varios puntos y, con ello, la Macro-F1. Los IC 95% lo reflejan.
- **Caída val→test:** ya se observó en `main_v1` (balanced accuracy y Macro-F1 bajaron 0.07–0.11). La sección 5 muestra la caída correspondiente a 384 px.
- **Temperatura y umbrales fijados en val:** su comportamiento en test es una prueba de transferencia, no un ajuste. Los umbrales MEL son bajos (alta sensibilidad: 0.04, 0.06, 0.07, 0.09, 0.10, 0.11, 0.12, 0.14, 0.16) porque T ≈ 2.6–3.8 suaviza mucho las probabilidades. Ningún intervalo equilibrado tocó el límite 0.01. Sin intervalo equilibrado en val (se usa `argmax`): `densenet121/seed43`.
- **Solo HAM10000:** no hay validación externa (otros dermatoscopios, poblaciones o centros).

## Historial de cambios
- **2026-11-04:** Generado por `training/scripts/report_phase_e2.py` (Adenda v7.0 §4).
