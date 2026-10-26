# Diagnóstico consolidado de E1_B y experimentos de validación (D1–D9, r1–r6)

Todas las decisiones y análisis de este informe se realizaron sobre el conjunto de validación (`val`, 1.431 imágenes, protocolo agrupado por `lesion_id`, semilla 42, `split_hash=6fe64fac8a2a80c1`). No se re-evaluó el conjunto de test durante el diagnóstico.

> **Nota crítica sobre las métricas históricas de test de E1_B:**
> Las cifras reportadas originalmente para `densenet121_20261022_170402` en test (`accuracy=0.5947`, `balanced_acc=0.5742`, `Macro-F1=0.5149`, `MEL recall=0.8365`) se obtuvieron porque `train.py` activaba por defecto un postprocesado con umbral `mel_threshold=0.17` sobre las probabilidades de test. **No son comparables con `argmax` puro.** El punto de referencia de validación con `argmax` puro es la receta **r3** (`val accuracy=0.8064`, `val balanced_acc=0.6869`, `val Macro-F1=0.6854`).

---

## 1. Diagnóstico sin reentrenar (D1–D6)

### D1 — Configuración efectiva (`densenet121_20261022_170402`)
- **Pérdida:** `SparseCategoricalCrossentropy` (`focal_active=False`).
- **Pesos de clase (`balanced_original`):**
  `akiec: 4.367, bcc: 2.792, bkl: 1.302, df: 12.462, mel: 1.285, nv: 0.213, vasc: 10.018`.
- **Optimizador:** Adam (`clipnorm=1.0`), Fase 1 `lr=1e-3`, Fase 2 `lr=1e-4`.
- **Callbacks:** `EarlyStopping(monitor="val_macro_f1", mode="max", patience=20)`, `ReduceLROnPlateau(monitor="val_macro_f1", mode="max", factor=0.3, patience=6)`, `ModelCheckpoint(monitor="val_macro_f1", mode="max")`.
- **Particiones (`label_map` idéntico en los 3 splits):** `train=7153`, `val=1431`, `test=1431`.

### D3 — Verificación de entradas
- Estadísticas post-pipeline (`densenet.preprocess_input`, modo `torch`):
  - Train: `R [-2.084, 2.249] (mean=0.538, std=1.612)`, `G [-2.036, 2.289] (mean=-0.107, std=1.255)`, `B [-1.804, 2.640] (mean=0.210, std=1.335)`.
  - Val: `R [-2.067, 2.249] (mean=0.433, std=1.554)`, `G [-2.036, 2.394] (mean=-0.113, std=1.237)`, `B [-1.804, 2.640] (mean=0.178, std=1.296)`.
- Orden de canales RGB verificado contra lectura directa con PIL (`max_abs_difference = 0.0`).
- Índices de clase y `sample_weights` alineados al 100 % con `label_map`.

### D5 — Reparto de predicciones en validación (`argmax`, Fase 2 original)

| Clase | Soporte val | % Real | % Predicho | Precisión | Recall | F1-score |
|---|---:|---:|---:|---:|---:|---:|
| `akiec` | 47 | 3.28 % | 3.91 % | 0.5357 | 0.6383 | 0.5825 |
| `bcc` | 74 | 5.17 % | 7.97 % | 0.4737 | 0.7297 | 0.5745 |
| `bkl` | 157 | 10.97 % | 17.96 % | 0.4202 | 0.6879 | 0.5217 |
| `df` | 16 | 1.12 % | 1.89 % | 0.4815 | 0.8125 | 0.6047 |
| `mel` | 159 | 11.11 % | 14.81 % | 0.3679 | 0.4906 | 0.4205 |
| `nv` | 958 | 66.95 % | 51.85 % | 0.9555 | 0.7401 | 0.8341 |
| `vasc` | 20 | 1.40 % | 1.61 % | 0.7391 | 0.8500 | 0.7907 |

- Global (`argmax` en val): `accuracy=0.7051`, `balanced_acc=0.7070`, `Macro-F1=0.6184`.

### D6 — Corrección posterior de priors en validación (`p'_c ∝ p_c · w_c^(-α)`)

| α | Accuracy | Balanced acc | Macro-F1 | MEL recall |
|---:|---:|---:|---:|---:|
| 0.00 | 0.7051 | 0.7070 | 0.6184 | 0.4906 |
| 0.25 | 0.7372 | 0.6890 | 0.6271 | 0.4277 |
| 0.50 | 0.7575 | 0.6471 | 0.6126 | 0.3459 |
| 0.75 | 0.7764 | 0.6129 | 0.6109 | 0.2956 |
| 1.00 | 0.7757 | 0.5884 | 0.6066 | 0.2390 |

---

## 2. Diagnóstico extendido (D7–D9)

### D7 — Qué evaluó realmente la corrida histórica
- `evaluate.py` usaba `argmax` puro por defecto, pero `train.py` invocaba `evaluate_model` con optimización de umbral MEL activada (`mel_threshold=0.17`).
- Evaluación con `argmax` puro de los checkpoints de `densenet121_20261022_170402` sobre `val`:

| Fase | Checkpoint | Accuracy | Balanced acc | Macro-F1 | MEL recall | Macro AUC | MEL AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| Fase 1 | `densenet121_20261022_170402_phase1/best_model.keras` | 0.674354 | 0.582575 | 0.536969 | 0.578616 | 0.915347 | 0.826485 |
| Fase 2 | `densenet121_20261022_170402_phase2/best_model.keras` | 0.705800 | 0.707160 | 0.618644 | 0.490566 | 0.938531 | 0.839895 |

### D8 — Sobreajuste controlado (256 imágenes de train, 60 épocas)
- Accuracy final en train: **1.000000** (`loss = 4.83e-5`).
- Media de valor absoluto de gradientes en primer batch:
  `first_conv: 0.0734`, `middle_conv: 0.00359`, `last_conv: 0.00187` (todas `> 1e-8`).
- Confirma que no hay bloqueo de grafo, compilación ni mixed precision durante el fine-tuning.

### D9 — Curvas de aprendizaje y caída prematura de LR
- Mejor época Fase 1 (0-based): `5`. Mejor época Fase 2 (0-based): `26`.
- En la corrida original, `ReduceLROnPlateau` sobre `val_macro_f1` (métrica ruidosa lote a lote) redujo el LR de `1e-4` a `3e-5` (época 13), `9e-6` (época 20) y `2.7e-6` (época 24) mientras la pérdida de entrenamiento seguía descendiendo (`1.685 → 0.829 → 0.635 → 0.566`), frenando prematuramente la adaptación del backbone.

---

## 3. Corridas de ablación en validación (r1–r6)

Configuraciones almacenadas en [`docs/resultados/E1B_configs/`](E1B_configs/):

- **r1:** `cosine_warmup` en Fase 2 (`lr_peak=5e-5`), pesos `balanced_original`.
- **r2:** `r1` + pesos `sqrt_balanced` (`w_c = (N / (C · N_c))^0.5`).
- **r3:** `r2` + `batch_size=64` y Fase 1 `lr=3e-4`.
- **r4:** `r3` + `BatchNorm` entrenable en Fase 2.
- **r5a / r5b:** `r3` con `lr_peak=2e-5` / `1e-4`.
- **r6:** muestreo balanceado (`sample_from_datasets`) sin pesos de clase. **Colapsó** (`val balanced_acc=0.3357`, `val Macro-F1=0.2873`) y fue eliminado del código activo.

| Corrida | Última acc | Última bal acc | Último Macro-F1 | Último MEL | Mejor acc | Mejor bal acc | Mejor Macro-F1 | Mejor MEL | Std Macro-F1 últimas 10 | Épocas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | 0.772886 | 0.697591 | 0.677097 | 0.528302 | 0.777778 | 0.697423 | 0.680687 | 0.584906 | 0.006135 | 40 |
| r2 | 0.816212 | 0.669560 | 0.676298 | 0.477987 | 0.814116 | 0.719927 | 0.698194 | 0.477987 | 0.013578 | 40 |
| **r3** | **0.806429** | **0.686875** | **0.685353** | **0.471698** | **0.812718** | **0.728086** | **0.705184** | **0.402516** | **0.007258** | **38** |
| r4 | 0.809224 | 0.675614 | 0.685864 | 0.540881 | 0.797345 | 0.716261 | 0.696223 | 0.477987 | 0.011400 | 34 |
| r5a | 0.800839 | 0.687181 | 0.682232 | 0.484277 | 0.809923 | 0.693796 | 0.689897 | 0.503145 | 0.006593 | 40 |
| r5b | 0.805031 | 0.663639 | 0.670676 | 0.471698 | 0.810622 | 0.694341 | 0.704110 | 0.528302 | 0.008957 | 40 |
| r6 (retirada) | 0.676450 | 0.335745 | 0.287286 | 0.578616 | 0.694619 | 0.301905 | 0.292453 | 0.320755 | 0.005521 | 40 |

## 4. Conclusión y receta adoptada
- Las corridas `r2`–`r5b` superan simultáneamente `accuracy >= 0.80`, `Macro-F1 >= 0.65` y `balanced_acc >= 0.65` con `argmax` puro en validación, con baja varianza al final del entrenamiento.
- Se adopta **r3** como receta estándar para modelos preentrenados (`training/config/recipes/pretrained_v1.yaml`), dejando la calibración del punto de operación de `mel` para la Fase E sobre validación antes de abrir el conjunto de test.

## Historial de cambios
- 2026-10-26: Consolidados `REPORTE.md` y `REPORTE_ADENDA.md` (D1–D9 y corridas r1–r6) en `docs/resultados/E1B_diagnostico.md`. Documentado que el resultado histórico de test de E1_B usó `mel_threshold=0.17` y que `r6` (muestreo balanceado) colapsó y fue retirado.

