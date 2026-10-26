# Documentación: Arquitecturas de Modelos y Recetas de Entrenamiento

## 1. Las 5 Arquitecturas Evaluadas

El registro de modelos (`training/src/models/model_registry.py`) implementa 5 arquitecturas que comparten la capa de salida `Dense(7, activation="softmax", dtype="float32")` para compatibilidad numérica bajo precisión mixta (`mixed_float16`):

| Arquitectura | Receta | `preprocess_fn` | Rango post-pipeline | Cabeza Clasificadora |
|---|---|---|---|---|
| `densenet121` | `pretrained_v1` | `densenet.preprocess_input` (Torch) | `[-2.12, 2.65]` | `GAP → Dropout(0.3) → Dense(256, relu) → Dropout(0.2) → Dense(7, softmax)` |
| `resnet50` | `pretrained_v1` | `resnet50.preprocess_input` (Caffe BGR) | B/G/R en `[-104, 151]` / `[-117, 138]` / `[-124, 131]` | `GAP → Dropout(0.3) → Dense(256, relu) → Dropout(0.2) → Dense(7, softmax)` |
| `mobilenetv3` (Large) | `pretrained_v1` | Identidad (`include_preprocessing=True`) | `[0, 255]` | `GAP → Dropout(0.3) → Dense(256, relu) → Dropout(0.2) → Dense(7, softmax)` |
| `densenet121_bilstm` | `pretrained_v1` | `densenet.preprocess_input` (Torch) | `[-2.12, 2.65]` | `Conv2D(256,1) → BN → ReLU → Reshape(49,256) → BiLSTM(128) → Dropout(0.3) → Flatten → Dense(128, relu) → Dense(7, softmax)` |
| `cnn_bilstm` | `scratch_v1` | `tf.image.per_image_standardization` | por imagen: media ≈ 0, std ≈ 1 | 5 bloques `Conv(3×3, same)→BN→ReLU→MaxPool(2)` (`32,64,128,256,256`) → `Reshape(49,256)` → `BiLSTM(128)` → `Dropout(0.3)` → `Flatten` → `Dense(128, relu)` → `Dense(7, softmax)` |

### 1.1 Detalles de la cabeza BiLSTM (`cnn_bilstm` y `densenet121_bilstm`)
- Tras reducir el mapa espacial de `224×224` a `7×7×256`, se reestructura mediante `Reshape((49, 256))` en una secuencia de **49 tokens espaciales de 256 dimensiones**.
- La capa `Bidirectional(LSTM(128, return_sequences=True))` utiliza los argumentos por defecto (sin `recurrent_dropout`) para ejecutar en el kernel acelerado de **cuDNN**.
- `cnn_bilstm` cuenta con `≈ 2.98M` parámetros entrenables.

---

## 2. Recetas de Entrenamiento (`training/config/recipes/`)

### 2.1 `pretrained_v1.yaml` (Receta `r3` para modelos preentrenados)
Adoptada a partir de la ablación `r1`–`r6` sobre el diagnóstico de `E1_B` ([`resultados/E1B_diagnostico.md`](resultados/E1B_diagnostico.md)):
- **Tamaño de lote:** `batch_size = 64`.
- **Pérdida y pesos:** `SparseCategoricalCrossentropy` con pesos por muestra `sqrt_balanced`.
- **Fase 1 (Cabezal, backbone congelado):** `Adam(lr=3e-4, clipnorm=1.0)`, hasta 15 épocas, `EarlyStopping(patience=5, monitor="val_macro_f1", mode="max")`.
- **Fase 2 (Fine-tuning):** descongelado `all_except_bn` (todas las capas del backbone entrenables salvo `BatchNormalization`, `bn_trainable=False`; en `densenet121` equivale a `7,134,407` parámetros entrenables con BN congelada y `7,218,055` con BN entrenable), recompilando siempre el modelo.
- **Schedule de Fase 2:** `cosine_warmup` determinístico (`lr_start=1e-5 → lr_peak=5e-5` en `warmup_epochs=2`, decaimiento coseno hasta `lr_end=1e-6` en 40 épocas), `EarlyStopping(patience=15, start_from_epoch=20, monitor="val_macro_f1", mode="max")`.

### 2.2 `scratch_v1.yaml` (Receta para `cnn_bilstm`)
- **Tamaño de lote:** `batch_size = 64`.
- **Optimizador y schedule:** `Adam(clipnorm=1.0)` con `cosine_warmup` (`lr_start=1e-5 → lr_peak=1e-3` en `warmup_epochs=3`, decaimiento coseno hasta `lr_end=1e-5` en 100 épocas), sin `ReduceLROnPlateau`.
- **Pesos y parada:** `sqrt_balanced`, `EarlyStopping(patience=20, start_from_epoch=30, monitor="val_macro_f1", mode="max")`.
- *Desviación documentada respecto al paper de referencia:* se emplea `batch_size=64` y `cosine_warmup` en lugar de `batch_size=32` y reducción por plateau para evitar el colapso prematuro de LR observado en D9.

---

## 3. Callbacks y Selección de Checkpoints

1. **`ValMacroMetrics` (primer callback):** evalúa el conjunto de validación al final de cada época e inyecta `val_macro_f1`, `val_bal_acc` y `val_mel_recall` en `logs` antes de que se ejecuten `ModelCheckpoint`, `EarlyStopping` o `ReduceLROnPlateau`.
2. **Prohibición de `mode="auto"`:** todos los callbacks que monitorean `val_macro_f1` especifican explícitamente `mode="max"`.
3. **Evaluación posterior:** carga siempre el mejor checkpoint (`best_model.keras`) de la última fase ejecutada y evalúa por defecto con `argmax` puro.

> **Nota histórica sobre `E1_B`:** Las métricas de test reportadas inicialmente para `E1_B` (`accuracy=0.5947`, `MEL recall=0.8365`) provinieron de la activación automática de `mel_threshold=0.17` en `train.py` y no son comparables con `argmax` puro. El punto de referencia de validación con `argmax` puro para DenseNet121 es `r3` (`val accuracy=0.8064`, `val balanced_acc=0.6869`, `val Macro-F1=0.6854`). El muestreo balanceado (`r6`) colapsó (`val balanced_acc=0.3357`) y se retiró.

## Historial de cambios
- **2026-10-26:** Actualizado con la especificación unificada de las 5 arquitecturas (`densenet121`, `resnet50`, `mobilenetv3` con `include_preprocessing=True`, `densenet121_bilstm` con proyección `Conv2D(256,1)→BN→ReLU`, y `cnn_bilstm`), las recetas `pretrained_v1.yaml` (r3) y `scratch_v1.yaml`, y el descongelado `all_except_bn`. Documentado que `E1_B` test (`0.5947` acc, `0.8365` MEL) usó umbral `0.17` y que `r6` colapsó y fue retirado.
- **2026-10-22:** Documentado el diagnóstico E1_B y la adenda v1.3 en RTX A4000.
- **2026-10-21:** Añadidas arquitecturas BiLSTM y selección por `val_macro_f1`.
