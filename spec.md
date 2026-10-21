# SPEC — Mejora del clasificador HAM10000 hacia las métricas del paper CNN-BiLSTM

Para: agente implementador · Proyecto: `tesis/` (módulos `preprocessing/` y `training/`)
Referencia: Rajeshkumar & Chowdhary (2026), Frontiers in AI (CNN-BiLSTM + ABCD).

---

## 0. Reglas para el agente

1. Antes de escribir código, lee: `docs/{training,arquitectura,configuracion}.md`, `docs/01_preprocessing.md`, `docs/02_augmentation.md`, `docs/03_model_architecture_and_training.md`, `training/config/training_config.yaml`, `preprocessing/config/pipeline_config.yaml`, `training/src/data/dataset_loader.py`, `training/src/training/{trainer,callbacks}.py`, `training/src/models/*`, `preprocessing/src/curation/split_generator.py`, `preprocessing/src/preprocessing/roi_segmentation.py`.
2. Respeta las convenciones: Registry (`ModelRegistry`), config-driven (YAML + override CLI/env), un módulo por responsabilidad, formato `.keras` (Keras 3), TF ≥ 2.15. Los notebooks no son código oficial.
3. Implementa por etapas, en orden. Cada etapa tiene criterio de aceptación. No avances si falla.
4. No inventes ni redondees resultados. Si una meta no se alcanza, reporta la brecha y la causa probable.
5. Las pruebas `[CPU]` deben correr sin GPU. El entrenamiento completo se ejecuta después en la máquina con GPU NVIDIA (o Colab): deja los comandos listos.
6. No borres `data/augmented/`. Solo deja de usarla mediante un flag.
7. Orden fijo de clases: reutiliza el `label_map.json` existente (alfabético: `akiec, bcc, bkl, df, mel, nv, vasc`; `MEL_IDX = 4`). No lo cambies.
8. Al terminar, actualiza los docs del proyecto con entrada en "Historial de cambios".

---

## 1. Objetivo y metas de métricas

### 1.1 Métricas
- **Primarias (selección de modelo y reporte):** Macro-F1, Balanced Accuracy (= recall macro), sensibilidad de MEL, AUC de MEL (MEL vs resto).
- **Secundarias:** Accuracy, Weighted-F1, precisión/recall/F1/especificidad por clase, AUC macro OvR, matriz de confusión.

**Por qué:** NV es ~67% del dataset. Un modelo que predice siempre NV obtiene ~67% de accuracy. Accuracy sola no distingue un modelo útil de uno colapsado. Las métricas macro castigan fallar en MEL, DF, VASC y AKIEC, que son las clases clínicamente relevantes. El anteproyecto compromete exactitud, sensibilidad, especificidad, precisión y F1: todas quedan cubiertas.

### 1.2 Dos protocolos de evaluación (se reportan ambos)

| Protocolo | Split | Uso |
|---|---|---|
| **B (principal, riguroso)** | Agrupado por `lesion_id`, estratificado por `dx`, ~71/14/14 | Resultado defendible en la tesis |
| **A (comparación con el paper)** | Aleatorio estratificado por imagen, 70/15/15 | Solo para comparar con las cifras del paper |

**Por qué:** HAM10000 tiene ~10,015 imágenes de ~7,470 lesiones. Una misma lesión aparece en varias fotos. Un split por imagen deja fotos de la misma lesión en train y test, y el modelo memoriza la lesión (fuga de datos). Eso infla las métricas entre 5 y 10 puntos según lo que reporta la literatura. El paper usa 7,010 imágenes de train (= 70% de 10,015), lo que indica split por imagen. Reproducir sus cifras exige el protocolo A. El protocolo B es el que mide generalización real. Reportar ambos permite compararte con el paper y mostrar rigor.

### 1.3 Metas

| Nivel | Protocolo | Accuracy | Macro-F1 | Balanced Acc | Sens. MEL |
|---|---|---|---|---|---|
| **Sanidad (gate)** | B | ≥ 0.80 | ≥ 0.65 | ≥ 0.65 | ≥ 0.65 |
| **Objetivo tesis** | B | 0.86–0.90 | 0.78–0.85 | 0.78–0.85 | ≥ 0.80 (AUC MEL ≥ 0.92) |
| **Paper** | A | ≥ 0.948 | F1 ≥ 0.9335 (abstract del paper) | — | — |

Notas:
- Las metas son rangos de trabajo según lo reportado en la literatura para HAM10000. No son garantía.
- No uses 98.7% como meta. Según la guía de replicación es un promedio ponderado o el mejor valor de validación, dominado por NV.
- Quedar por debajo del gate de Sanidad indica un error de pipeline, no una limitación del modelo. Depura antes de seguir.

---

## 2. Diagnóstico: causas de ~65% y su corrección

| # | Causa | Evidencia | Corrección |
|---|---|---|---|
| 1 | Solo se ejecutó la Fase 1 con backbone congelado (264K de 7.3M params entrenables) | `training_log.csv` | Fine-tuning real (Etapa 5) |
| 2 | Sobremuestreo offline ×14 (98,239 aumentadas + 7,010 = 105,248/época, ~8 min/época) | docs 02 y 03 | Entrenar solo con originales + aumento online (Etapas 2 y 5) |
| 3 | Train se mide sobre distribución balanceada artificialmente y val sobre la natural: train 85% vs val 68% no son comparables | doc 03 §4.1 | Split antes de todo, mismas distribuciones naturales en val/test (Etapa 1) |
| 4 | Class weights calculados después del sobremuestreo (≈1.0) o doble corrección | comparation.md | Calcular sobre originales de train (Etapa 2) |
| 5 | Split sin agrupar por `lesion_id` | `dataset_loader._load_class_folders` | Etapa 1 |
| 6 | Callbacks monitorean `val_accuracy`, que favorece a NV | doc 03 §4 | Monitorear `val_macro_f1` (Etapa 3) |
| 7 | Fine-tuning de solo 2 bloques a LR 1e-5 (adaptación mínima a texturas dermatoscópicas) | doc 03 §2 | Etapa 5 |
| 8 | Cabeza GAP descarta el layout espacial; sin ABCD; sin ROI | comparation.md | Etapas 4 y 6 |

---

## 3. Etapas de implementación

### Etapa 0 — Diagnóstico del modelo actual (≈15 min, solo si existe un `best_model.keras`)

**Qué:** Con un script suelto, evalúa el mejor checkpoint actual sobre val. Calcula matriz de confusión, balanced accuracy y porcentaje de predicciones por clase.

**Por qué:** Si ≥ 90% de las predicciones son NV, el modelo colapsó a la clase mayoritaria (problema de pesos/pérdida/pipeline). Si no colapsó, el problema es discriminación entre clases minoritarias (problema de features/fine-tuning). Cambia dónde buscar primero.

**Aceptación:** Resumen de 5 líneas con el modo de falla y las dos cifras clave (balanced acc y % predicho NV).

---

### Etapa 1 — Splits reproducibles (protocolos A y B)

**Archivos:** `training/src/data/splits.py` (nuevo), `training/scripts/make_splits.py` (CLI). Si `preprocessing/src/curation/split_generator.py` ya existe, corrígelo y reutilízalo en lugar de duplicar.

```python
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

def make_split_grouped(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """meta: columnas image_id, lesion_id, dx. Devuelve meta + columna 'split'."""
    meta = meta.reset_index(drop=True).copy()
    meta["split"] = "train"
    # 1/7 -> test (~14.3%)
    sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    tv_idx, te_idx = next(sg.split(meta, meta["dx"], groups=meta["lesion_id"]))
    meta.loc[te_idx, "split"] = "test"
    tv = meta.loc[tv_idx]
    # 1/6 del resto -> val (~14.3% del total)
    sg2 = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    _, va_pos = next(sg2.split(tv, tv["dx"], groups=tv["lesion_id"]))
    meta.loc[tv.index[va_pos], "split"] = "val"
    return meta

def make_split_random(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    meta = meta.reset_index(drop=True).copy()
    tr, tmp = train_test_split(meta, test_size=0.30, stratify=meta["dx"], random_state=seed)
    va, te = train_test_split(tmp, test_size=0.50, stratify=tmp["dx"], random_state=seed)
    meta["split"] = "train"
    meta.loc[va.index, "split"] = "val"
    meta.loc[te.index, "split"] = "test"
    return meta
```

Guarda el resultado en `training/splits/ham10000_{grouped|random}_seed42.csv` con columnas `image_id, lesion_id, dx, split`. Todos los experimentos leen ese CSV. Nadie vuelve a hacer `train_test_split` dentro del loader.

**Por qué:** `StratifiedGroupKFold` mantiene todas las fotos de una lesión en el mismo conjunto y conserva proporciones de clase aproximadas. Persistir el split en CSV hace comparables todos los experimentos y la repetición exacta.

**Aceptación `[CPU]`:**
- Protocolo B: intersección de `lesion_id` entre train/val/test = ∅ (assert).
- Proporción por clase en cada split dentro de ±3 puntos de la global.
- Tamaños ≈ 71/14/14 (B) y 70/15/15 (A).

---

### Etapa 2 — Pipeline de datos (rápido, sin sobremuestreo offline)

**Archivos:** `training/src/data/dataset_loader.py`, `training/src/data/class_weights.py`, `training_config.yaml`.

**Decisiones:**

1. **`data.use_augmented: false`.** El loader lee solo imágenes de `data/processed/` filtradas por el CSV de split. Ninguna imagen de `augmented/` entra a train, val ni test.
   **Por qué:** (a) cada época pasa de ~105k a ~7k imágenes, de minutos a segundos; (b) con el sobremuestreo offline los class weights quedan ≈1.0 y se pierde la penalización a clases minoritarias; (c) si una imagen aumentada y su original caen en splits distintos, hay fuga. El aumento online da la misma regularización sin esos costos.

2. **Cache en RAM de uint8.** Cargar y redimensionar una vez (10,015 × 224×224×3 ≈ 1.5 GB), `.cache()` antes del shuffle.
   **Por qué:** elimina el costo de decodificar PNG cada época.

3. **Class weights sobre el train original:** `w_c = N / (C · N_c)` (fórmula del paper).
   Valores esperados (sanity): nv≈0.21, mel≈1.29, bkl≈1.30, bcc≈2.78, akiec≈4.37, vasc≈10.1, df≈12.4 (tolerancia ±15%).
   **Por qué:** compensa el desbalance real. Aplícalos como `sample_weight` por elemento del dataset (no uses `class_weight=` en `fit` a la vez).

4. **Aumento online** (solo train), aplicado después de `batch()` para vectorizar:
   - Flip horizontal+vertical, rotación ±20°, zoom ±10%, brillo ±0.15 y contraste ±0.15 sobre valores [0,255].
   - **Sin cambios de hue.**
   **Por qué:** el matiz está ligado a la patología (azul-gris, marrón oscuro). Rotación y flips son seguros porque las lesiones no tienen orientación fija. Se usa `fill_mode="reflect"` para evitar esquinas negras nuevas.

5. **Normalización después del aumento**, vía `builder.get_preprocess_fn()`:
   - CNN-BiLSTM desde cero: `tf.image.per_image_standardization` (z-score por imagen, como el paper).
   - DenseNet121: `densenet.preprocess_input`.
   **Por qué:** un backbone preentrenado necesita la normalización con la que fue entrenado. Un modelo desde cero se beneficia de estandarizar iluminación por imagen.

6. **Val/test:** sin shuffle, sin aumento (determinístico).

```python
def build_dataset(df, split, cfg, preprocess_fn, class_weight_vec=None):
    d = df[df.split == split]
    ds = tf.data.Dataset.from_tensor_slices((d.path.values, d.label.values.astype("int32")))
    ds = ds.map(_load_uint8_224, num_parallel_calls=AUTOTUNE).cache()
    if split == "train":
        ds = ds.shuffle(len(d), seed=cfg.seed, reshuffle_each_iteration=True)
    ds = ds.batch(cfg.batch_size)
    f32 = lambda x: tf.cast(x, tf.float32)
    if split == "train":
        ds = ds.map(lambda x, y: (augment(f32(x), training=True), y), AUTOTUNE)
    else:
        ds = ds.map(lambda x, y: (f32(x), y), AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess_fn(x), y), AUTOTUNE)
    if split == "train" and class_weight_vec is not None:
        w = tf.constant(class_weight_vec, tf.float32)
        ds = ds.map(lambda x, y: (x, y, tf.gather(w, y)), AUTOTUNE)
    return ds.prefetch(AUTOTUNE)
```

`augment` = `keras.Sequential([RandomFlip("horizontal_and_vertical"), RandomRotation(20/360, fill_mode="reflect"), RandomZoom(0.1, fill_mode="reflect"), RandomBrightness(0.15, value_range=(0,255)), RandomContrast(0.15)])`.
Si estas capas fallan dentro de `tf.data` en tu versión, muévelas al inicio del modelo (activas solo en entrenamiento) y mueve también la normalización al modelo.

**Aceptación `[CPU]`:**
- Un batch de train tiene forma `(32,224,224,3)` float32.
- Dos pasadas por val producen tensores idénticos.
- Dos pasadas por train producen tensores distintos.
- Pesos de clase dentro de tolerancia.
- Ninguna ruta de `augmented/` aparece en ningún dataset.
- Tamaños de dataset = tamaños del CSV de split.

---

### Etapa 3 — Callbacks y métricas de selección

**Archivo:** `training/src/training/callbacks.py`.

Nuevo callback que calcula en cada época `val_macro_f1`, `val_bal_acc` y `val_mel_recall`, e inyecta los valores en `logs`:

```python
import numpy as np, tensorflow as tf
from sklearn.metrics import f1_score, balanced_accuracy_score, recall_score

class ValMacroMetrics(tf.keras.callbacks.Callback):
    def __init__(self, val_ds, y_val, mel_idx=4):
        super().__init__()
        self.val_ds, self.y, self.mel = val_ds, np.asarray(y_val), mel_idx
    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(self.val_ds, verbose=0).argmax(1)
        logs["val_macro_f1"] = f1_score(self.y, pred, average="macro")
        logs["val_bal_acc"] = balanced_accuracy_score(self.y, pred)
        logs["val_mel_recall"] = recall_score(self.y == self.mel, pred == self.mel)
```

- Debe ir **primero** en la lista de callbacks, para que `ModelCheckpoint`, `EarlyStopping`, `ReduceLROnPlateau` y `CSVLogger` vean las claves nuevas.
- `ModelCheckpoint`, `EarlyStopping` y `ReduceLROnPlateau` monitorean `val_macro_f1`, `mode="max"`. `EarlyStopping` con `restore_best_weights=True`.
- Desempate entre checkpoints: mayor `val_mel_recall`.

**Por qué:** `val_accuracy` premia predecir NV. Macro-F1 pondera todas las clases igual y es estable con desbalance. `val_loss` oscila con class weights altos (documentado en el proyecto).

**Aceptación:** corrida de 2 épocas sobre 256 imágenes: las tres claves aparecen en `training_log.csv` y `ModelCheckpoint` guarda sin warnings.

---

### Etapa 4 — Arquitecturas (registradas en `ModelRegistry`)

Cada builder expone `build()`, `get_preprocess_fn()`, `get_unfreeze_prefix()` como los existentes. Salida siempre `Dense(7, softmax, dtype="float32")` (necesario con mixed precision).

#### 4.1 `cnn_bilstm` — réplica del paper (entrenada desde cero)

```python
from tensorflow import keras
from tensorflow.keras import layers

def build(input_shape=(224,224,3), n_classes=7, filters=(32,64,128,256,256),
          lstm_units=128, dense_units=128, dropout=0.3, n_clinical=0):
    img = keras.Input(shape=input_shape, name="image")
    x = img
    for f in filters:
        x = layers.Conv2D(f, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D(2)(x)               # 224 -> 7 tras 5 bloques
    h, w, c = x.shape[1:]
    x = layers.Reshape((h * w, c))(x)               # (49, 256): 49 "pasos" espaciales
    x = layers.Bidirectional(layers.LSTM(lstm_units, return_sequences=True))(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Flatten()(x)
    x = layers.Dense(dense_units, activation="relu")(x)
    inputs = img
    if n_clinical > 0:                              # fusión ABCD (Etapa 6)
        clin = keras.Input(shape=(n_clinical,), name="abcd")
        c_ = layers.Dense(32, activation="relu")(clin)
        c_ = layers.Dropout(0.2)(c_)
        x = layers.Concatenate()([x, c_])
        x = layers.Dense(64, activation="relu")(x)
        x = layers.Dropout(0.2)(x)
        inputs = [img, clin]
    out = layers.Dense(n_classes, activation="softmax", dtype="float32")(x)
    return keras.Model(inputs, out, name="cnn_bilstm")
```

**Por qué esta arquitectura:**
- GAP promedia el mapa 7×7 y pierde *dónde* está cada patrón. La asimetría y la distribución del pigmento son información posicional. Reshape a 49 pasos + BiLSTM recorre la lesión en ambos sentidos y modela relaciones entre regiones.
- No cambies LSTM a `recurrent_dropout` ni a activaciones no estándar: perderías el kernel cuDNN y el entrenamiento sería ~10× más lento.
- La fusión ABCD pasa por `Dense(32)` y se concatena **después** de `Dense(128)`. Concatenar 12 números a un vector de 12,544 los vuelve despreciables para la red.
- Parámetros esperados: ≈3.0M (conv ≈0.98M, BiLSTM ≈0.39M, Dense(128) ≈1.6M). Si el paper reporta 3.8M, el detalle que difiere no está especificado. Registra `model.count_params()` en `run_config.json` y no persigas el número.

#### 4.2 `densenet121_bilstm` — híbrido (backbone preentrenado + BiLSTM)

```python
base = keras.applications.DenseNet121(include_top=False, weights="imagenet",
                                      input_shape=(224,224,3))
img = keras.Input(shape=(224,224,3), name="image")
x = base(img, training=False)                 # BN del backbone siempre en modo inferencia
x = layers.Conv2D(256, 1, use_bias=False)(x)  # 7x7x1024 -> 7x7x256
x = layers.BatchNormalization()(x)
x = layers.ReLU()(x)
# desde aquí idéntico a cnn_bilstm: Reshape(49,256) -> BiLSTM(128) -> Dropout(0.3)
# -> Flatten -> Dense(128) -> [fusión ABCD opcional] -> Dense(7, softmax)
```

**Por qué:**
- El backbone preentrenado ya trae filtros de borde/textura. En 7k imágenes entrenar 5 bloques desde cero rinde menos que adaptar un backbone, y esto es lo que la literatura reporta de forma consistente para HAM10000.
- Se conserva la idea del paper (modelado secuencial espacial) sobre un extractor más fuerte.
- La `Conv2D(256,1)` reduce 1024→256 canales para mantener los tokens del BiLSTM en 256-d, igual que el paper.
- Mantén el cabezal Flatten del paper en esta primera versión para aislar la variable "BiLSTM". Si hay sobreajuste evidente (train−val > 15 puntos de macro-F1), prueba la variante `head: pool` = `GlobalAveragePooling1D ⊕ GlobalMaxPooling1D` sobre la salida del BiLSTM.

#### 4.3 `densenet121` (baseline, ya existe)
Se conserva como referencia (GAP + Dense(256)). Corrige solo la estrategia de entrenamiento (Etapa 5).

**Aceptación `[CPU]`:**
- Forward pass con 2 imágenes: salida `(2,7)`, filas suman 1.
- Tokens del BiLSTM = 49 (assert sobre `x.shape`).
- `model.summary()` guardado.
- **Prueba de sobreajuste:** el modelo llega a >95% de accuracy de train sobre 64 imágenes en ≤50 épocas (comprueba que la arquitectura y el gradiente funcionan).
- Para los modelos con ABCD, forward con las dos entradas.

---

### Etapa 5 — Recetas de entrenamiento

**Común:** `Adam(clipnorm=1.0)`, batch 32, loss `SparseCategoricalCrossentropy` con sample weights (Etapa 2), semilla fija, mixed precision `mixed_float16` en GPU NVIDIA con tensor cores. Métricas de Keras: accuracy y `SparseClassRecall` de MEL (ya existe).

**`cnn_bilstm` (desde cero):** una sola fase, end-to-end.
- LR 1e-3, hasta 100 épocas.
- `EarlyStopping(patience=20)`, `ReduceLROnPlateau(factor=0.5, patience=6, min_lr=1e-7)`.
- **Por qué:** sin pesos preentrenados no hay nada que proteger: todo se entrena desde el inicio, como en el paper. `clipnorm` estabiliza el LSTM.

**`densenet121_bilstm` y `densenet121` (preentrenados):**
- **Fase 1:** backbone congelado, LR 1e-3, hasta 15 épocas, `EarlyStopping(patience=5)`.
  *Por qué:* entrena la cabeza nueva (inicialización aleatoria) sin que gradientes ruidosos dañen el backbone.
- **Fase 2:** descongelar **todo el backbone excepto las capas BatchNormalization**, **recompilar**, LR 1e-4, hasta 60 épocas, `EarlyStopping(patience=12)`, `ReduceLROnPlateau(factor=0.3, patience=4)`.
  *Por qué:* dermatoscopía difiere mucho de ImageNet, y los filtros de bajo y medio nivel también deben adaptarse. Descongelar solo 2 bloques a 1e-5 apenas cambia el modelo. Mantener las BN congeladas (estadísticas fijas) evita inestabilidad con batches de 32. Es el origen del salto de ~65% hacia 85%+.
- Cambiar `trainable` sin recompilar no tiene efecto: recompila siempre.

Guarda por corrida en `experiments/<run_id>/`: `run_config.json` (config completa, hash del CSV de split, protocolo, seed, params), `training_log.csv`, `best_model.keras`.

**Aceptación:** una corrida de humo de 3 épocas en cada arquitectura completa sin errores y la loss de train baja. `[CPU]` sobre 256 imágenes.

---

### Etapa 6 — Segmentación ROI y características ABCD (opcional con gate)

**Archivos:** `preprocessing/src/preprocessing/roi_segmentation.py` (revisar/ajustar), `preprocessing/src/preprocessing/abcd_features.py` (nuevo), `preprocessing/scripts/run_abcd_extraction.py` (nuevo). Colócalos en el motor de preprocesamiento compartido: la inferencia web debe poder importarlos sin tocar `src/curation/`.

**Segmentación** (sobre la imagen ya preprocesada):
1. Máscara válida: `suma_RGB > 15`, erosionada 9×9. Excluye el padding negro y el viñeteado.
2. Gris → `GaussianBlur(7×7)` → umbral de Otsu **solo sobre píxeles válidos**, invertido (la lesión es más oscura que la piel).
3. Apertura y cierre morfológico (elipse 7×7), rellenar huecos.
4. Elegir el componente conexo de mayor área, penalizando los que tocan el borde.
5. **Fallback:** si el área está fuera de 2–90% del área válida, usar una elipse central (60% del área válida) y poner `seg_ok = 0`. Registra el % de fallbacks (esperado < 15%).

**Vector de 12 características** (orden fijo):

| Grupo | Features | Fórmula |
|---|---|---|
| A (asimetría) | `asym_major`, `asym_minor` | Alinear la máscara al eje principal (momentos: θ = ½·atan2(2μ11, μ20−μ02)); `1 − IoU(M, flip(M))` sobre cada eje |
| B (borde) | `log_compactness`, `solidity` | `log(P²/(4πA))`; `A / A_hull` |
| C (color) | `std_R`, `std_G`, `std_B`, `entropy_gray`, `delta_L` | Desv. estándar por canal dentro de la máscara (/255); entropía del histograma de gris (32 bins) en la máscara; `media_gris(piel válida fuera de la máscara) − media_gris(lesión)` |
| D (diámetro) | `diam_rel`, `area_frac` | `√(4A/π)/224`; `A / área_válida` |
| calidad | `seg_ok` | 1 si no hubo fallback |

**Por qué estas definiciones:** la asimetría sobre ejes principales no depende de cómo quedó rotada la lesión. La compacidad y la solidez miden irregularidad del borde. La desviación y la entropía de color capturan heterogeneidad cromática. El diámetro es relativo al tamaño de imagen, porque HAM10000 no trae escala en mm. No se implementa la "E" de ABCDE: requiere seguimiento en el tiempo, que el dataset no tiene.

**Procesamiento de las features:**
- Una fila por `image_id`, calculada sobre la imagen original preprocesada (no sobre las aumentadas). Salida: `training/features/abcd_features.csv`.
- `StandardScaler` ajustado **solo con train**, guardado como `experiments/<run_id>/abcd_scaler.joblib`.
- `export.py` debe exportar el scaler junto al modelo. `inference_pipeline.py` usará el mismo módulo de extracción y el mismo scaler.

**Por qué las features salen de la original:** flips y rotaciones no cambian A, B ni C. El zoom ±10% cambia D de forma menor y aceptable.

**ROI crop (ablación opcional E5):** recortar el bounding box de la máscara con 15% de margen (cuadrado) y reescalar a 224 → `data/processed_roi/` (una sola copia, sin aumentos).
**Por qué:** reduce piel periférica y viñeteado. Se evalúa como ablación porque puede quitar contexto útil.

**Aceptación `[CPU]`:**
- 20 imágenes con máscara superpuesta guardadas en `docs/figs/` para inspección visual.
- Sin NaN/inf en el CSV.
- Fallbacks < 15%.
- Test unitario con máscara sintética: círculo → `asym ≈ 0`, `compactness ≈ 1`.

**Regla de decisión:** conservar ABCD solo si mejora el Macro-F1 de val del híbrido de forma consistente entre las 3 seeds (ganancia media > desviación estándar). En caso contrario se reporta como ablación negativa. Es un resultado válido para la tesis.

---

### Etapa 7 — Evaluación

**Archivos:** `training/evaluate.py`, `training/src/evaluation/metrics.py`.

Para cada modelo evaluado sobre test, genera `summary.json` con:
- accuracy, balanced accuracy, macro-F1, weighted-F1, macro precisión/recall.
- Por clase: precisión, recall (sensibilidad), especificidad (OvR), F1, soporte.
- AUC OvR por clase y macro; sensibilidad, especificidad y AUC de MEL vs resto.
- Matriz de confusión (conteos y normalizada por fila) en CSV y PNG.
- IC 95% por bootstrap (1000 remuestreos, percentiles 2.5/97.5) para accuracy, macro-F1, balanced acc y sensibilidad de MEL.
- Flag `--tta`: promedio de probabilidades sobre 4 vistas (original, flip H, flip V, flip H+V).

**Por qué:** el test tiene clases diminutas (DF ≈ 17 imágenes). Sin intervalos de confianza una diferencia de 1–2 puntos no es interpretable. TTA con flips suele sumar entre 0.5 y 1.5 puntos sin reentrenar.

**Regla:** el test se evalúa **una sola vez por configuración final**. Selección de hiperparámetros y de checkpoint: solo con val.

**Aceptación `[CPU]`:** con un modelo aleatorio y datos sintéticos, el JSON contiene todas las claves y los valores están en rango. Para un clasificador perfecto sintético, todas las métricas dan 1.0.

---

### Etapa 8 — Matriz de experimentos y reglas de decisión

| ID | Modelo | Protocolo | Propósito |
|---|---|---|---|
| E0 | Modelo actual | — | Diagnóstico (Etapa 0) |
| E1 | `densenet121` (GAP), Fase 1+2 corregidas | B | Baseline con pipeline arreglado. **Gate de Sanidad** |
| E2 | `cnn_bilstm` desde cero | B | Réplica del paper |
| E3 | `densenet121_bilstm` | B | Híbrido |
| E4 | E3 + ABCD | B | Aporte de las características clínicas |
| E5 | Mejor de E3/E4 + ROI crop (opcional) | B | Aporte de la segmentación |
| E6 | Mejor configuración × 3 seeds (42, 43, 44) + TTA | B | Resultado final, media ± desviación |
| E7 | `cnn_bilstm` (E2) y mejor híbrido | A | Comparación directa con el paper |

**Reglas:**
- Tras E1: si accuracy < 0.80 o balanced acc < 0.65 en val, **detente** y depura el pipeline (revisa normalización, orden de clases, fugas, pesos) antes de E2.
- Mejor modelo = mayor `val_macro_f1`; desempate por `val_mel_recall`.
- Si la precisión de MEL cae mucho por pesos altos, o `val_macro_f1` oscila, prueba `class_weights.mode: sqrt_balanced` (`w = (N/(C·N_c))^0.5`). Es un peso más suave, con menos presión sobre clases pequeñas.
- Si hay OOM: batch 16.

**Entregable:** `experiments/results_table.csv` con columnas `exp_id, model, protocol, seed, accuracy, bal_acc, macro_f1, weighted_f1, mel_sens, mel_spec, mel_auc, macro_auc, params, sec_per_epoch`. Con esto se arma la tabla de ablación de la tesis: GAP vs BiLSTM, con/sin ABCD, congelado vs fine-tuning, con/sin ROI, protocolo A vs B.

---

### Etapa 9 — Compatibilidad con la app web y documentación

- `export.py` guarda `.keras` + `label_map.json` + `abcd_scaler.joblib` (si aplica). Verifica que el modelo recargado produce las mismas predicciones que el original (diferencia < 1e-5).
- El despliegue es local con backend Python: usa `.keras` directamente. La conversión a TFLite de BiLSTM no es requisito.
- Si el modelo ganador usa ABCD, `inference_pipeline.py` debe calcular segmentación y features con el mismo código y el mismo scaler antes de predecir. Esto agrega latencia y un punto de falla. Documéntalo como costo frente a la ganancia medida.
- Actualiza con "Historial de cambios": `training.md`, `arquitectura.md`, `configuracion.md`, `02_augmentation.md` (el sobremuestreo offline deja de usarse), `03_model_architecture_and_training.md` (nueva estrategia de fases y de monitoreo).

---

## 4. Cambios de configuración (adaptar al esquema YAML existente)

```yaml
data:
  use_augmented: false
  split: {protocol: grouped, seed: 42, csv: splits/ham10000_grouped_seed42.csv}   # grouped | random
  cache_in_memory: true
  clinical_features: {enabled: false, csv: features/abcd_features.csv}
  roi_crop: false
augmentation_online: {flip: horizontal_and_vertical, rotation_deg: 20, zoom: 0.1, brightness: 0.15, contrast: 0.15}
class_weights: {mode: balanced_original}   # balanced_original | sqrt_balanced | none
model: {architecture: cnn_bilstm}          # cnn_bilstm | densenet121_bilstm | densenet121
training:
  batch_size: 32
  optimizer: {name: adam, clipnorm: 1.0}
  scratch:    {epochs: 100, lr: 1.0e-3, es_patience: 20, rlr_patience: 6, rlr_factor: 0.5}
  phase1:     {epochs: 15,  lr: 1.0e-3, es_patience: 5}
  phase2:     {epochs: 60,  lr: 1.0e-4, es_patience: 12, rlr_patience: 4, rlr_factor: 0.3, unfreeze: all_except_bn}
callbacks: {monitor: val_macro_f1, mode: max, restore_best_weights: true}
hardware: {mixed_precision: true}
```

## 5. Lista de pruebas (`training/tests/`)

`test_splits.py`, `test_class_weights.py`, `test_dataset.py`, `test_models.py` (incluye overfit de 64 imágenes), `test_callbacks.py`, `test_metrics.py`, `test_abcd.py`. Todas `[CPU]`. Deben pasar antes de lanzar cualquier entrenamiento largo.