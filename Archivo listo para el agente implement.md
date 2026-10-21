# SPEC MAESTRO — Cierre de pipeline y experimentos E1–E7
## HAM10000 · Tesis · Deadline: 28-nov-2026 (38 días)

**Para:** agente implementador  
**Proyecto:** `tesis/` (módulos `preprocessing/` y `training/`)  
**Referencia base:** `spec.md` v1 + Rajeshkumar & Chowdhary (2026)  
**Fecha:** 21-oct-2026

---

## 0. Situación confirmada y baseline real

### 0.1 El baseline actual es protocolo A (contaminado por fuga)

El único experimento medido hasta hoy (`densenet121_phase1_phase2`, accuracy 0.850, MEL recall 0.581) se entrenó con **split aleatorio por imagen** (`train_test_split(..., stratify=df['label'])` en `dataset_loader._load_class_folders`, sin `groups=lesion_id`).

**Evidencia irrefutable (verificada por el usuario):**

- El soporte en test es exactamente 1,503 = 15.00% de 10,015 imágenes, y los conteos por clase coinciden al entero con 15% de cada clase (NV: 1,006; MEL: 167; BKL: 165; BCC: 77; AKIEC: 49; VASC: 22; DF: 17).
- En HAM10000 hay ~7,470 lesiones para 10,015 imágenes. Un split agrupado por `lesion_id` **no puede** producir esos enteros proporcionales exactos en las 7 clases simultáneamente. El split usado fue por imagen.

**Consecuencia:** 0.850 / 0.581 **no es generalización real**. Es el resultado de un modelo que memorizó texturas y tonos de piel compartidos entre fotos de la misma lesión.

### 0.2 Implicaciones para el plan

| Hecho | Consecuencia |
|---|---|
| Baseline = protocolo A | El "gate de sanidad" de 0.80 accuracy **no aplica** como umbral inicial. E1_B es el nuevo punto de partida. |
| El paper (94.8% abstract, 98.7% tablas) también es protocolo A | La comparación con el paper solo es válida bajo protocolo A (E7). Bajo B, ambos caen. |
| La caída esperada A→B es 5–10 pts | E1_B probablemente dé 0.78–0.85 accuracy. **Es esperado, no un fallo de pipeline.** |
| El MEL recall (0.581) es aún peor bajo B | La brecha real de MEL recall es probablemente 0.55–0.62, no 0.581. Cerrarla es el trabajo central de la tesis. |

### 0.3 Qué medir primero (regla de oro)

> **E1 bajo protocolo B, con pipeline corregido, es el primer número válido del proyecto. Ningún otro experimento (E2–E7) se lanza antes de tenerlo.**

Ese número define:
- La línea base real de la tesis.
- El umbral del gate de sanidad empírico (no inventado).
- El presupuesto de mejora que E3/E4 deben aportar (≥ +1 pt macro-F1 sobre E1_B, si no, no vale la pena).

### 0.4 Cronograma embebido (5.5 semanas, 38 días)

```
Semana 1 (21-oct → 28-oct)  Fase A + Fase B + E1_B + E2_B
Semana 2 (29-oct → 05-nov)  E3_B + ABCD + E4_B + E7_A
Semana 3 (06-nov → 12-nov)  E6 (3 seeds + TTA) + export + figuras + app
Semana 4 (13-nov → 21-nov)  Redacción: Metodología + Resultados
Semana 5 (22-nov → 28-nov)  Redacción: Discusión + Conclusiones + entrega
```

**Regla de oro del cronograma:** *todos los experimentos deben estar congelados el 12-nov.* La semana 3 **no** admite corridas nuevas de modelos. Si algo falla, se recorta (ver §4.7) antes que invadir la redacción.

---

## 1. Reglas para el agente implementador

1. **Leer primero** (en este orden): `spec.md` v1, `docs/training.md`, `docs/arquitectura.md`, `docs/configuracion.md`, `docs/01_preprocessing.md`, `docs/02_augmentation.md`, `docs/03_model_architecture_and_training.md`, `training/config/training_config.yaml`, `preprocessing/config/pipeline_config.yaml`, `training/src/data/dataset_loader.py`, `training/src/training/{trainer,callbacks,loss_functions}.py`, `training/src/models/*`, `training/src/evaluation/metrics.py`, `preprocessing/src/curation/split_generator.py`, `preprocessing/src/preprocessing/roi_segmentation.py`.
2. **Respetar convenciones:** `ModelRegistry`, config-driven (YAML + CLI/env override), un módulo por responsabilidad, `.keras` (Keras 3), TF ≥ 2.15, `SparseCategoricalCrossentropy` con `sample_weight`.
3. **Orden estricto:** §2 → §3 → §4 → §5 → §6 → §7. No avanzar si los tests `[CPU]` de la sección no pasan.
4. **No inventar resultados.** Si una meta no se alcanza, reportar la brecha con evidencia (`val_metrics`, matriz de confusión por clase, `mel_recall` por clase).
5. **Los tests `[CPU]` corren sin GPU.** El entrenamiento se lanza después en GPU NVIDIA.
6. **No borrar `data/augmented/`.** Solo dejar de usarla (`use_augmented: false`).
7. **Orden de clases fijo:** `akiec, bcc, bkl, df, mel, nv, vasc`; `MEL_IDX = 4`. Reutilizar `label_map.json`.
8. **Persistir split en CSV** antes de cualquier entrenamiento. Ningún script hace `train_test_split` fuera de `splits.py` / `make_splits.py`.
9. **E1_B primero.** No lanzar E2–E7 hasta que E1_B pase el gate (§2.5) y su `summary.json` esté completo.
10. **Actualizar `docs/training.md` "Historial de cambios"** al final de cada sección, con: fecha, archivos, decisión, resultado medido.

---

## 2. Fase A — Correcciones P0 (semana 1, sin GPU)

### 2.1 Split persistido forzado en ambos modos de carga

**Qué:** el `DatasetLoader` debe **siempre** leer el CSV de split configurado y filtrar por `split`. Nunca `SplitGenerator`, `train_test_split` ni `StratifiedGroupKFold` dentro del loader.

**Dónde:** `training/src/data/splits.py` (nuevo), `training/src/data/dataset_loader.py`, `training/scripts/make_splits.py` (nuevo).

**Cómo:**

```python
# training/src/data/splits.py
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

def make_split_grouped(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    meta = meta.reset_index(drop=True).copy()
    meta["split"] = "train"
    sg = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    tv_idx, te_idx = next(sg.split(meta, meta["dx"], groups=meta["lesion_id"]))
    meta.loc[te_idx, "split"] = "test"
    tv = meta.loc[tv_idx]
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

def load_split(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"image_id", "split"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} debe tener {required}, tiene {set(df.columns)}")
    if not set(df["split"]).issubset({"train", "val", "test"}):
        raise ValueError(f"Valores inválidos en {csv_path}: {set(df['split'])}")
    return df
```

```python
# dataset_loader — _load_dataframe(split)
def _load_dataframe(self, split: str) -> pd.DataFrame:
    split_df = load_split(self.cfg.data.split.csv)   # SIEMPRE el CSV
    if self.cfg.data.data_mode in ("class_folders", "auto"):
        rows = []
        for class_dir in sorted(Path(self.cfg.data.data_dir).iterdir()):
            if not class_dir.is_dir(): continue
            label = self.label_map[class_dir.name]
            for img_path in class_dir.glob("*.png"):
                rows.append({"image_id": img_path.stem, "path": str(img_path), "label": label})
        files_df = pd.DataFrame(rows)
    else:  # preprocessing
        files_df = pd.read_csv(self.cfg.data.metadata_csv)
        files_df["label"] = files_df["dx"].map(self.label_map)
    merged = files_df.merge(split_df[["image_id", "split"]], on="image_id", how="inner")
    if merged["split"].nunique() == 0:
        raise ValueError("Ninguna imagen de data_dir aparece en el CSV de split.")
    return merged[merged["split"] == split].reset_index(drop=True)
```

**Por qué:** hoy, si `data_mode: auto` cae en `preprocessing`, el loader genera su propio split y el CSV configurado **no se usa**. Dos corridas "iguales" pueden usar splits distintos. El CSV es el contrato que hace comparables E1–E7 y reproducible cualquier repetición.

**Aceptación `[CPU]`** (`training/tests/test_splits.py`):
- Protocolo B: `set(train.lesion_id) ∩ set(val.lesion_id) == set()`, análogo con test.
- Proporciones por clase en cada split dentro de ±3 pts de la global.
- `test_loader_uses_csv`: CSV sintético 90/5/5 → loader respeta esos conteos (no los defaults).

---

### 2.2 Augmentación **antes** de `preprocess_input`

**Qué:** pipeline `tf.data` = `uint8 → augmentación (float32 en [0,255]) → preprocess_input → modelo`.

**Dónde:** `dataset_loader.build_dataset` + `build_augment_fn`.

**Cómo:**

```python
def build_dataset(df, split, cfg, preprocess_fn, class_weight_vec=None, augment_fn=None):
    d = df[df.split == split]
    ds = tf.data.Dataset.from_tensor_slices((d.path.values, d.label.values.astype("int32")))
    ds = ds.map(_load_uint8_224, num_parallel_calls=AUTOTUNE).cache()
    if split == "train":
        ds = ds.shuffle(len(d), seed=cfg.seed, reshuffle_each_iteration=True)
    ds = ds.batch(cfg.batch_size)
    if split == "train" and augment_fn is not None:
        ds = ds.map(lambda x, y: (augment_fn(tf.cast(x, tf.float32)), y), AUTOTUNE)
    else:
        ds = ds.map(lambda x, y: (tf.cast(x, tf.float32), y), AUTOTUNE)
    ds = ds.map(lambda x, y: (preprocess_fn(x), y), AUTOTUNE)   # normalización DESPUÉS
    if split == "train" and class_weight_vec is not None:
        w = tf.constant(class_weight_vec, tf.float32)
        ds = ds.map(lambda x, y: (x, y, tf.gather(w, y)), AUTOTUNE)
    return ds.prefetch(AUTOTUNE)

def build_augment_fn(cfg):
    return keras.Sequential([
        layers.RandomFlip("horizontal_and_vertical", seed=cfg.seed),
        layers.RandomRotation(20/360, fill_mode="reflect", seed=cfg.seed),
        layers.RandomZoom(0.1, fill_mode="reflect", seed=cfg.seed),
        layers.RandomBrightness(0.15, value_range=(0, 255), seed=cfg.seed),
        layers.RandomContrast(0.15, seed=cfg.seed),
    ], name="augment")
```

**Por qué:** `RandomBrightness(0.15)` sobre datos ya normalizados (en `[-1,1]` o centrados) **no es ±15% de brillo de la imagen original**; rompe la semántica clínica. Cada backbone (`densenet.preprocess_input`, `resnet50.preprocess_input`, `per_image_standardization`) espera píxeles en `[0,255]`.

**Aceptación `[CPU]`** (`test_dataset.py`):
- `test_augmentation_before_normalization`: dos batches train consecutivos → tensores distintos; valores tras `preprocess_input` en rango esperado por backbone.
- `test_augmentation_deterministic_in_val`: val dos veces → idéntico.
- `test_augmentation_stochastic_in_train`: train dos veces → distinto.

---

### 2.3 ABCD conectado al `DatasetLoader` + `StandardScaler`

**Qué:** unir las 12 features ABCD por `image_id`, escalarlas con `StandardScaler` **ajustado solo con train**, y entregar `((imagen, abcd), label)` cuando `data.clinical_features.enabled: true`.

**Dónde:** `training/src/data/abcd_scaler.py` (nuevo), `dataset_loader.py`, `training/scripts/prepare_abcd.py` (nuevo), `training/export.py`, `training/evaluate.py`.

**Cómo:**

```python
# training/src/data/abcd_scaler.py
import joblib, numpy as np
from sklearn.preprocessing import StandardScaler

ABCD_COLUMNS = [
    "asym_major", "asym_minor", "log_compactness", "solidity",
    "std_R", "std_G", "std_B", "entropy_gray", "delta_L",
    "diam_rel", "area_frac", "seg_ok",
]

def fit_scaler(train_df):
    s = StandardScaler()
    s.fit(train_df[ABCD_COLUMNS].values.astype(np.float32))
    return s

def save_scaler(s, path):
    joblib.dump({"scaler": s, "columns": ABCD_COLUMNS}, path)

def load_scaler(path):
    o = joblib.load(path)
    assert o["columns"] == ABCD_COLUMNS
    return o["scaler"]
```

```python
# dataset_loader — cuando clinical_features.enabled
feats = abcd_df.loc[df["image_id"], ABCD_COLUMNS].values.astype(np.float32)
feats = scaler.transform(feats)                          # (N, 12)
ds = tf.data.Dataset.from_tensor_slices(((paths, feats), labels))
# modelo construido con n_clinical=12
```

**Por qué:** el spec v1 define `n_clinical` en el modelo pero **el pipeline nunca entrega el tensor clínico**. Sin esta conexión, E4 no existe. El scaler debe ajustarse solo con train (media/std del test contaminaría el train) y serializarse (inferencia web sin él = predicciones degradadas sin error visible).

**Aceptación `[CPU]`** (`test_abcd.py`):
- `test_fit_only_on_train`: medias ≈ 0 y std ≈ 1 sobre train, **no** sobre val.
- `test_scaler_roundtrip`: save + load → `transform` idéntico (diff < 1e-6).
- `test_dataset_with_abcd`: batches `((img (B,224,224,3), abcd (B,12)), label (B,))`.
- `test_model_with_two_inputs`: forward `densenet121_bilstm(n_clinical=12)` sobre 2 muestras → `(2,7)`, filas suman 1.

---

### 2.4 Fine-tuning completo excepto BatchNorm

**Qué:** fase 2 descongela **todo el backbone excepto `BatchNormalization`** (no solo `conv4_block`/`conv5_block`).

**Dónde:** `training/src/models/densenet121_builder.py`, `densenet121_bilstm_builder.py`, `training/src/training/trainer.py`.

**Cómo:**

```python
def get_unfreeze_config(self, model):
    base = next(l for l in model.layers if "densenet" in l.name.lower())
    trainable, frozen = [], []
    for layer in base.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False
            frozen.append(layer.name)
        else:
            layer.trainable = True
            trainable.append(layer.name)
    return trainable, frozen

# En Trainer (fase 2):
for layer in base.layers:
    layer.trainable = not isinstance(layer, layers.BatchNormalization)
model.compile(optimizer=Adam(1e-4, clipnorm=1.0), loss=loss_fn, metrics=[...])
# Recompilar es OBLIGATORIO: cambiar trainable sin recompilar no tiene efecto.
```

**Por qué:** el baseline actual (0.850/0.581) descongeló solo `conv4` (~4% del backbone). Los filtros de bajo/medio nivel siguen siendo de ImageNet (gatos, coches) y no se adaptan a texturas dermatoscópicas. La literatura de HAM10000 es consistente: el salto de ~0.85 a ~0.88+ viene de descongelar todo el backbone con LR bajo. Mantener BN congeladas con batch 32 evita inestabilidad de `running_mean/var`. **Este es el cambio de mayor impacto y el más barato.**

**Aceptación `[CPU]`** (`test_models.py::test_unfreeze_all_except_bn`):
- Todos los `BatchNormalization` con `trainable=False`.
- `Conv2D` de todos los bloques con `trainable=True`.
- `trainable_params` > 5M (vs. ~264K del baseline actual).

---

### 2.5 Gate de sanidad recalibrado + ejecutable

**Qué:** `check_gate.py` que falla con exit ≠ 0 si el `summary.json` de un experimento no cumple. **Umbrales recalibrados** para protocolo B (no 0.80 accuracy, que era umbral para A).

**Dónde:** `training/scripts/check_gate.py`.

**Umbrales finales:**

| Métrica | Umbral | Razón |
|---|---|---|
| `accuracy` | ≥ 0.72 | Detección de colapso a NV (~0.67 si predice siempre NV). No es meta de calidad. |
| `balanced_accuracy` | ≥ 0.55 | Detección de colapso. |
| `macro_f1` | ≥ 0.55 | Detección de colapso. |
| `mel_recall` | ≥ 0.50 | Detección de MEL nunca predicho. |

**Por qué estos y no 0.80/0.65/0.65/0.65:** el gate es **detección de bugs de pipeline**, no calidad de modelo. Con protocolo B, la calidad se mide contra **E1_B medido**, no contra un número inventado. Si E1_B da 0.72 accuracy y los tests CPU pasan, el pipeline está sano; la calidad la juzga el director con E1_B como referencia.

**Aceptación:** `check_gate.py experiments/<run>/` con métricas simuladas por debajo → exit 1; con métricas por encima → exit 0.

---

## 3. Fase B — Estrategia para cerrar la brecha de MEL recall

**Cascada de decisión.** Aplicar en orden. Detenerse en el primer paso que cumpla `val_mel_recall ≥ 0.75` **y** `val_macro_f1 ≥ 0.70` **y** `val_bal_acc` no caiga más de 3 pts respecto al paso anterior.

| Paso | Acción | Impacto esperado | Costo |
|---|---|---|---|
| 1 | Fine-tuning completo excepto BN (§2.4) | +10–15 pts MEL | Bajo |
| 2 | `class_weights: sqrt_balanced` | +3–5 pts | Muy bajo |
| 3 | Focal loss `gamma=2` | +3–8 pts | Bajo |
| 4 | Threshold tuning de MEL sobre val (§3.3) | +5–10 pts (baja precision) | Muy bajo |
| 5 | E4 con ABCD | +5–10 pts | Medio |
| 6 | TTA + ensemble 3 seeds | +2–5 pts | Alto |

### 3.1 `sqrt_balanced` class weights

```python
def compute_class_weights(labels, n_classes, mode="balanced_original"):
    counts = np.clip(np.bincount(labels, minlength=n_classes).astype(np.float64), 1.0, None)
    N = counts.sum()
    if mode == "none":          return np.ones(n_classes, dtype=np.float32)
    if mode == "balanced_original": w = N / (n_classes * counts)
    elif mode == "sqrt_balanced":   w = np.sqrt(N / (n_classes * counts))
    else: raise ValueError(mode)
    return w.astype(np.float32)
```

**Por qué:** `balanced_original` da ~12× para DF/VASC, robando capacidad a MEL. `sqrt_balanced` reduce los pesos extremos a la raíz (DF ≈ 3.5×, MEL ≈ 1.14×). Es intermedio, no reemplazo.

**Aceptación `[CPU]`:** `sqrt_balanced` = raíz de `balanced_original` (tolerancia 1e-5). Valores esperados: `nv≈0.46, mel≈1.14, bkl≈1.14, bcc≈1.67, akiec≈2.09, vasc≈3.18, df≈3.52`.

### 3.2 Focal loss

```python
class SparseFocalLoss(tf.keras.losses.Loss):
    def __init__(self, gamma=2.0, name="sparse_focal"):
        super().__init__(name=name, reduction="sum_over_batch_size")
        self.gamma = float(gamma)
    def call(self, y_true, y_pred):
        y_true = tf.cast(tf.reshape(y_true, [-1]), tf.int32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        p_true = tf.gather(y_pred, y_true, batch_dims=1)
        ce = -tf.math.log(p_true)
        return tf.pow(1.0 - p_true, self.gamma) * ce
```

**Por qué:** focal loss concentra el gradiente en los ejemplos difíciles (MEL confundido con NV, DF con VASC). Complementa a los class weights: los pesos corrigen el **prior**; focal corrige la **dificultad por ejemplo**. Estándar en literatura de melanoma.

**Aceptación `[CPU]`:** `gamma=0` ≈ `SparseCategoricalCrossentropy` (tol 1e-5); `gamma=2` penaliza más `p_true=0.1` que `p_true=0.9`.

### 3.3 Threshold tuning de MEL

```python
def optimize_mel_threshold(y_true, y_proba, mel_idx=4, min_recall=0.80,
                            sweep=np.arange(0.05, 0.55, 0.01)):
    y_true, y_proba = np.asarray(y_true), np.asarray(y_proba)
    best, fallback = None, None
    for t in sweep:
        pred = y_proba.argmax(1)
        pred[y_proba[:, mel_idx] > t] = mel_idx
        rec = recall_score(y_true == mel_idx, pred == mel_idx, zero_division=0)
        prec = precision_score(y_true == mel_idx, pred == mel_idx, zero_division=0)
        f1m = f1_score(y_true, pred, average="macro")
        cand = {"threshold": float(t), "macro_f1": f1m, "mel_recall": rec, "mel_precision": prec}
        if rec >= min_recall and (best is None or f1m > best["macro_f1"]): best = cand
        if fallback is None or rec > fallback["mel_recall"] or (rec == fallback["mel_recall"] and f1m > fallback["macro_f1"]):
            fallback = cand
    chosen = best or fallback
    chosen["applied"] = best is not None
    return chosen

def apply_mel_threshold(y_proba, threshold, mel_idx=4):
    pred = np.asarray(y_proba).argmax(1)
    pred[np.asarray(y_proba)[:, mel_idx] > threshold] = mel_idx
    return pred
```

Uso en `evaluate.py`:
1. `y_proba_val` → `best = optimize_mel_threshold(...)`.
2. Si `best["applied"]`: re-evaluar test con `apply_mel_threshold(y_proba_test, best["threshold"])`.
3. Guardar `best` en `summary.json` + `run_config.json` + `model_config.json` (export).

**Por qué:** el modelo puede tener `p(MEL)=0.35` cuando la clase es MEL pero `p(NV)=0.40`. `argmax` pierde ese caso. Bajar el umbral recupera MEL a costa de algunos NV — trade-off correcto en tesis clínica. Se ajusta en **val, nunca en test** (fuga). Debe exportarse para que la app reproduzca las métricas.

**Aceptación `[CPU]`** (`test_metrics.py`):
- `test_threshold_tuning_perfect`: MEL perfecto → `mel_recall≈1.0`, `applied=True`.
- `test_threshold_tuning_no_mel`: modelo nunca predice MEL → `applied=False`, fallback.
- `test_apply_threshold`: con threshold aplicado, `mel_recall ≥ min_recall` cuando `applied=True`.

### 3.4 Orden completo de la cascada

```
E1 (fine-tuning completo) → val_macro_f1, val_mel_recall
  ↓
Si val_mel_recall < 0.70: E1 con sqrt_balanced
  ↓
Si sigue < 0.70: E1 con sparse_focal, gamma=2
  ↓
Si sigue < 0.75: E4 (ABCD) es OBLIGATORIO
  ↓
Threshold tuning sobre val → test final
  ↓
Si test_mel_recall ≥ 0.80 y test_macro_f1 ≥ 0.78:
   congelar y lanzar E6 (3 seeds + TTA)
```

---

## 4. Fase C — Experimentos E1–E7 con cronograma

### 4.1 Semana 1 (21 → 28 oct): pipeline + E1_B + E2_B

**Lunes–martes (21–22 oct):** implementar §2 completo + tests CPU al 100%.

**Miércoles (23 oct):** generar splits canónicos:
```bash
python training/scripts/make_splits.py --protocol grouped --seed 42
python training/scripts/make_splits.py --protocol random  --seed 42
# → training/splits/ham10000_grouped_seed42.csv
# → training/splits/ham10000_random_seed42.csv
```

**Jueves (24 oct):** lanzar **E1_B** (`densenet121`, `--protocol grouped`, fine-tuning completo).

**Viernes (25 oct):**
- `check_gate.py experiments/<E1>/` → exit 0.
- Inspeccionar `summary.json` → `mel_recall`. Si < 0.70, aplicar cascada §3.4 (rerun con `sqrt_balanced`, luego `sparse_focal`).
- Registrar E1_B como **baseline oficial de la tesis**.

**Sábado–domingo (26–27 oct):** lanzar **E2_B** (`cnn_bilstm` desde cero, `--protocol grouped`). Es el modelo más lento; si no termina el domingo, se corta y se reporta como "E2 inconcluso" (no es crítico).

**Lunes 28 oct:** buffer para bugs de última hora.

### 4.2 Semana 2 (29 oct → 05 nov): híbrido + ABCD + E7

**Mar–mié (29–30 oct):**
- Implementar `preprocessing/scripts/run_abcd_extraction.py` (invoca `abcd_features.py` sobre `processed/`).
- `python training/scripts/prepare_abcd.py` → `abcd_features.csv` + `abcd_scaler_seed42.joblib` (fit solo train).
- Verificar 20 imágenes con máscara superpuesta en `docs/figs/`.

**Jue (31 oct):** lanzar **E3_B** (`densenet121_bilstm`, sin ABCD).

**Vie (01 nov):** lanzar **E4_B** (E3 + ABCD, `clinical_features.enabled: true`).

**Sáb (02 nov):** lanzar **E7_A** (`densenet121_bilstm`, `--protocol random`). Compara con el paper.

**Dom–lun (03–04 nov):**
- Consolidar `experiments/results_table.csv` con E1_B, E2_B, E3_B, E4_B, E7_A.
- **Decisión:** si E4_B no mejora a E3_B en macro-F1 ≥ 1 pt, ABCD no aporta → reportar como ablación negativa (resultado válido).
- **Decisión:** el ganador es el mayor `val_macro_f1`; desempate por `val_mel_recall`.

**Mar 05 nov:** buffer + actualizar `docs/training.md`.

### 4.3 Semana 3 (06 → 12 nov): robustez + export + figuras

**Mié–jue (06–07 nov):** lanzar **E6**: ganador × seeds 42, 43, 44 + TTA. 3 corridas × ~4 h = 12 h GPU.

**Vie (08 nov):**
- `export.py` con `mel_threshold` + `abcd_scaler.joblib` (si aplica) + `label_map.json` + `model_config.json`.
- Test de recarga (`diff < 1e-5`) sobre los 5 modelos.
- Verificar app web (`inference_pipeline.py`).

**Sáb (09 nov):** generar figuras definitivas:
- Matrices de confusión (E1_B vs E4_B vs E7_A).
- Curvas ROC por clase (E4_B).
- Curvas de entrenamiento (loss + macro-F1 por época).
- 20 máscaras ROI de inspección.
- Distribución de predicciones por clase (para detectar colapso).

**Dom–lun (10–11 nov):** consolidar `experiments/results_table.csv` final + `summary.json` de todos los experimentos. **Congelar resultados.** No más runs.

**Mar 12 nov:** actualizar `docs/` con "Historial de cambios" + nota metodológica §4.4. Cerrar experimentos.

### 4.4 Nota metodológica obligatoria (en `docs/training.md`)

Añadir literalmente:

> **Protocolo A vs B — interpretación de resultados.**  
> El protocolo A (aleatorio por imagen) reproduce la metodología del paper Rajeshkumar & Chowdhary (2026) y sirve para comparación directa, pero **infla las métricas entre 5 y 10 puntos** por fuga de lesiones: una misma lesión aparece en train y test. El protocolo B (agrupado por `lesion_id`) es el resultado **defendible** de la tesis. Todo reporte que muestre ambas columnas debe etiquetarlas explícitamente y **no** presentar el accuracy de A como generalización. El baseline del proyecto (0.850 accuracy, 0.581 MEL recall) fue protocolo A; el baseline oficial es **E1_B**, medido con pipeline corregido.

**Por qué:** sin esta nota, el jurado puede interpretar 94.8% como generalización real. Es rigor metodológico, no marketing.

### 4.5 E5 (ROI crop) — solo si la semana 2 termina antes del viernes 01-nov

**Qué:** `preprocessing/scripts/run_roi_crop.py` + flag `data.roi_crop`. Genera `data/processed_roi/` con bounding box de la máscara + 15% margen + resize 224.

**Regla de decisión:** si el miércoles 30-oct el pipeline de E3_B ya está corriendo sin errores, dedicar 4 h a E5. Si no, **descartar E5** y documentarlo como "ablación no ejecutada por restricción de tiempo" (válido en tesis).

**Por qué:** con 38 días totales y 3 semanas de redacción intocables, E5 es la ablación menos informativa. Recortarla no debilita la tesis.

---

## 5. Reproducibilidad y estadística

### 5.1 Hash del split en `run_config.json`

```python
import hashlib
def compute_file_hash(path, algo="sha256", n_chars=16):
    h = hashlib.new(algo)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n_chars]
```

Llamar al inicio de `train.py`; guardar en `run_config.json["split_hash"]`.

**Por qué:** si alguien regenera el CSV, el hash cambia. Sin él, dos corridas "iguales" pueden diferir sin que nadie lo note.

### 5.2 Bootstrap CI

```python
def bootstrap_ci(y_true, y_pred, metric_fn, n_boot=1000, ci=0.95, seed=42):
    rng = np.random.default_rng(seed)
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    n = len(y_true)
    point = metric_fn(y_true, y_pred)
    idx = rng.integers(0, n, (n_boot, n))
    boots = np.array([metric_fn(y_true[i], y_pred[i]) for i in idx])
    alpha = (1 - ci) / 2
    return {"value": float(point),
            "ci_lower": float(np.percentile(boots, 100 * alpha)),
            "ci_upper": float(np.percentile(boots, 100 * (1 - alpha)))}
```

Aplicar a `accuracy`, `macro_f1`, `balanced_accuracy`, `mel_recall`.

**Por qué:** test tiene DF ≈ 17 imágenes. Diferencia de 1–2 pts de macro-F1 entre modelos no es interpretable sin IC.

### 5.3 Test de export/recarga

`training/tests/test_export.py`:
```python
def test_export_roundtrip(tmp_path, sample_ds):
    model = build_model(...)
    p = tmp_path / "m.keras"
    model.save(p)
    reloaded = tf.keras.models.load_model(p, compile=False)
    preds1 = model.predict(sample_ds, verbose=0)
    preds2 = reloaded.predict(sample_ds, verbose=0)
    assert np.allclose(preds1, preds2, atol=1e-5)
```

Pasar con los 5 modelos; con dos entradas cuando `n_clinical > 0`.

**Por qué:** `export.py` puede guardar un modelo que en producción difiere del original (scaler olvidado, normalización movida). Bug silencioso.

### 5.4 `EpochTimer` + `count_params`

```python
class EpochTimer(tf.keras.callbacks.Callback):
    def on_epoch_begin(self, epoch, logs=None): self._t0 = time.time()
    def on_epoch_end(self, epoch, logs=None):
        if logs is not None: logs["sec_per_epoch"] = time.time() - self._t0
```

Orden de callbacks: `ValMacroMetrics → EpochTimer → ModelCheckpoint → EarlyStopping → ReduceLROnPlateau → CSVLogger → TensorBoard`.

Registrar `model.count_params()` y `sum(p.numpy().size for p in model.trainable_weights)` en `run_config.json`.

**Por qué:** `sec_per_epoch` alimenta el presupuesto y detecta regresiones. `count_params` verifica el conteo del paper (~3.8M) vs real (~3.0M) sin perseguir el número.

---

## 6. Expectativas numéricas (B vs A)

Con pipeline corregido y ABCD conectado:

| Métrica | Protocolo B (defendible) | Protocolo A (comparación paper) | Notas |
|---|---|---|---|
| Accuracy | **0.78 – 0.86** | 0.88 – 0.94 | Bajo B, caída esperada A→B de 5–10 pts |
| Macro-F1 | **0.72 – 0.82** | 0.85 – 0.92 | VASC/DF (< 20 test) limitan el techo |
| Balanced Acc | **0.72 – 0.82** | 0.85 – 0.92 | Similar a macro-F1 |
| MEL recall | **0.75 – 0.88** | 0.90 – 0.96 | Solo alcanzable con threshold tuning + ABCD |
| MEL AUC | **0.90 – 0.95** | 0.95 – 0.98 | Más estable que recall |
| **98.7%** | **No alcanzable** | Tampoco con pipeline limpio | El paper usa A + weighted avg sobre NV. No perseguirlo. |

**Regla de reporte:** en la tesis, la tabla de resultados debe mostrar **ambas columnas** (B y A) con etiquetas explícitas. La conclusión se ancla en B; A es solo comparación con el paper.

---

## 7. Tests `[CPU]`

Todos deben pasar antes de lanzar cualquier entrenamiento > 1 época.

| Archivo | Pruebas nuevas |
|---|---|
| `test_splits.py` | `test_loader_uses_csv`, `test_grouped_no_leakage`, `test_random_proportions` |
| `test_dataset.py` | `test_augmentation_before_normalization`, `test_augmentation_deterministic_in_val`, `test_augmentation_stochastic_in_train`, `test_class_weights_in_tolerance`, `test_no_augmented_path` |
| `test_class_weights.py` | `test_balanced_original`, `test_sqrt_balanced`, `test_none` |
| `test_abcd.py` | `test_fit_only_on_train`, `test_scaler_roundtrip`, `test_dataset_with_abcd`, `test_model_with_two_inputs` |
| `test_models.py` | `test_unfreeze_all_except_bn`, `test_forward_shape_all_models`, `test_bilstm_tokens_49`, `test_overfit_64_images` |
| `test_loss.py` | `test_focal_zero_gamma_is_ce`, `test_focal_gamma_positive` |
| `test_callbacks.py` | `test_val_macro_metrics_in_logs`, `test_epoch_timer_in_logs`, `test_callback_order` |
| `test_metrics.py` | `test_bootstrap_ci_range`, `test_threshold_tuning_perfect`, `test_threshold_tuning_no_mel`, `test_apply_threshold` |
| `test_export.py` | `test_export_roundtrip` (5 modelos), `test_scaler_exported_if_abcd` |
| `test_gate.py` | `test_gate_pass`, `test_gate_fail_missing_metric`, `test_gate_fail_below_threshold` |
| `test_protocol.py` | `test_run_config_has_protocol_and_hash` |

---

## 8. Archivos a crear/modificar

| Archivo | Acción | Propósito | Semana |
|---|---|---|---|
| `training/src/data/splits.py` | CREAR | `make_split_grouped`, `make_split_random`, `load_split` | 1 |
| `training/scripts/make_splits.py` | CREAR | CLI que genera los CSVs | 1 |
| `training/src/data/dataset_loader.py` | MODIFICAR | split CSV forzado, augment antes de preprocess, ABCD, ROI flag | 1 |
| `training/src/data/class_weights.py` | MODIFICAR | `sqrt_balanced` | 1 |
| `training/src/data/abcd_scaler.py` | CREAR | fit/save/load + columnas | 1 |
| `training/src/training/loss_functions.py` | MODIFICAR | `SparseFocalLoss` | 1 |
| `training/src/training/trainer.py` | MODIFICAR | unfreeze all except BN, loss configurable, scaler, protocol | 1 |
| `training/src/training/callbacks.py` | MODIFICAR | `EpochTimer`, orden de callbacks | 1 |
| `training/src/evaluation/metrics.py` | MODIFICAR | `bootstrap_ci`, `optimize_mel_threshold`, `apply_mel_threshold` | 1 |
| `training/src/utils/hashing.py` | CREAR | `compute_file_hash` | 1 |
| `training/src/models/densenet121_builder.py` | MODIFICAR | `get_unfreeze_config` | 1 |
| `training/src/models/densenet121_bilstm_builder.py` | MODIFICAR | `get_unfreeze_config` | 1 |
| `training/train.py` | MODIFICAR | `--protocol`, hash, count_params | 1 |
| `training/evaluate.py` | MODIFICAR | threshold tuning, bootstrap CI, TTA, scaler | 1 |
| `training/export.py` | MODIFICAR | reconocer nuevas arquitecturas, exportar scaler + `mel_threshold` | 3 |
| `training/scripts/check_gate.py` | CREAR | gate ejecutable | 1 |
| `training/scripts/prepare_abcd.py` | CREAR | fit + save scaler | 2 |
| `preprocessing/scripts/run_abcd_extraction.py` | CREAR | invoca `abcd_features.py` | 2 |
| `preprocessing/scripts/run_roi_crop.py` | CREAR (opcional) | `data/processed_roi/` | 2 (si hay tiempo) |
| `training/config/training_config.yaml` | MODIFICAR | nuevas claves (§9) | 1 |
| `training/tests/*` | CREAR | las pruebas de §7 | 1–2 |
| `docs/*.md` | MODIFICAR | historial + nota metodológica | 3 |

---

## 9. Configuración YAML (`training_config.yaml`)

```yaml
data:
  use_augmented: false
  data_mode: auto
  split:
    protocol: grouped
    seed: 42
    csv: "splits/ham10000_grouped_seed42.csv"
  cache_in_memory: true
  clinical_features:
    enabled: false
    csv: "features/abcd_features.csv"
    scaler: "features/abcd_scaler_seed42.joblib"
  roi_crop: false

augmentation_online:
  flip: horizontal_and_vertical
  rotation_deg: 20
  zoom: 0.1
  brightness: 0.15
  contrast: 0.15

class_weights:
  mode: balanced_original          # balanced_original | sqrt_balanced | none

model:
  architecture: densenet121        # cnn_bilstm | densenet121_bilstm | densenet121 | resnet50 | mobilenetv3
  n_clinical: 0

training:
  batch_size: 32
  optimizer: {name: adam, clipnorm: 1.0}
  loss: sparse_categorical_crossentropy   # sparse_categorical_crossentropy | sparse_focal
  focal_gamma: 2.0
  scratch:
    epochs: 100
    lr: 1.0e-3
    es_patience: 20
    rlr_patience: 6
    rlr_factor: 0.5
  phase1:
    epochs: 15
    lr: 1.0e-3
    es_patience: 5
  phase2:
    epochs: 60
    lr: 1.0e-4
    es_patience: 12
    rlr_patience: 4
    rlr_factor: 0.3
    unfreeze: all_except_bn        # NUEVO

callbacks:
  monitor: val_macro_f1
  mode: max
  restore_best_weights: true

evaluation:
  mel_threshold:
    enabled: true
    min_recall: 0.80
    sweep_min: 0.05
    sweep_max: 0.55
    sweep_step: 0.01
  bootstrap:
    n_boot: 1000
    ci: 0.95
  tta: false

hardware:
  mixed_precision: true
```

---

## 10. Definition of Done

### 10.1 Al cierre de la semana 1 (28-oct)

- [ ] Tests CPU de §2, §3.1, §3.2, §3.3 pasan al 100%.
- [ ] `training/splits/ham10000_grouped_seed42.csv` y `random_seed42.csv` generados.
- [ ] `check_gate.py` implementado.
- [ ] `experiments/<E1>/summary.json` con: `protocol`, `split_hash`, `total_params`, `trainable_params`, `mel_threshold`, `mel_recall_argmax`, `mel_recall_thresholded`, `bootstrap_ci` para 4 métricas.
- [ ] E1_B pasó el gate; E1_B registrado como baseline oficial.
- [ ] E2_B lanzado (o documentado como "no terminó a tiempo, se reporta parcialmente").

### 10.2 Al cierre de la semana 2 (05-nov)

- [ ] `features/abcd_features.csv` + `abcd_scaler_seed42.joblib` generados (fit solo train).
- [ ] E3_B y E4_B entrenados y evaluados.
- [ ] E7_A entrenado (protocolo A).
- [ ] `experiments/results_table.csv` con E1_B, E2_B, E3_B, E4_B, E7_A.
- [ ] Decisión ABCD: aporta o no aporta (documentada).
- [ ] E5 (ROI): ejecutado o descartado explícitamente.

### 10.3 Al cierre de la semana 3 (12-nov)

- [ ] E6 completado: 3 seeds (42, 43, 44) + TTA sobre el ganador.
- [ ] `export.py` exporta `.keras` + `label_map.json` + `abcd_scaler.joblib` (si aplica) + `mel_threshold`.
- [ ] Test de recarga con `diff < 1e-5` pasa con los 5 modelos.
- [ ] App web verificada con el modelo exportado.
- [ ] Figuras definitivas en `docs/figs/` (confusión, ROC, curvas, máscaras).
- [ ] `docs/training.md` con "Historial de cambios" + nota metodológica §4.4.
- [ ] **Resultados congelados.** No más runs.

### 10.4 Al cierre de la semana 5 (28-nov)

- [ ] Documento de tesis escrito con: Metodología, Resultados (B y A), Discusión, Conclusiones.
- [ ] Tablas construidas desde `results_table.csv` + `summary.json`.
- [ ] Comparación con el paper anclada en protocolo A, conclusión anclada en B.
- [ ] Nota metodológica incluida en la tesis.

---

## 11. Lo que este spec **no** cubre

- Reentrenamiento de `resnet50` / `mobilenetv3` (quedan como comparación histórica).
- Conversión a TFLite de modelos con BiLSTM (despliegue local con `.keras`).
- Implementación de la "E" de ABCDE (HAM10000 no tiene seguimiento temporal).
- Cambios al motor de preprocesamiento más allá de `run_abcd_extraction.py` y `run_roi_crop.py`.
- Escritura de la tesis (la hace el usuario en semanas 4–5).

---

**Fin del spec maestro.**
```

---

## Resumen de lo que cambia respecto a la versión anterior

1. **§0 deja de ser "verificar" y pasa a ser "confirmado".** El baseline es A. E1_B es el primer número válido. El gate se recalibra a umbrales de detección de bugs (0.72/0.55/0.55/0.50), no de calidad.

2. **Cronograma embebido** en §4 y en Definition of Done por semana. El agente sabe qué entregar cada viernes.

3. **E5 (ROI) degradado** a "solo si la semana 2 termina antes del viernes 01-nov". Con 38 días, es la ablación menos informativa.

4. **Expectativas numéricas ajustadas** (§6): B cae 5–10 pts respecto a A. MEL recall objetivo 0.75–0.88 bajo B. No perseguir 98.7%.

5. **Nota metodológica** (§4.4) obligatoria en `docs/training.md`, para que el jurado no confunda A con generalización.

6. **Regla de oro del cronograma** (§0.4): todos los experimentos congelados el 12-nov. La semana 3 no admite runs nuevas.

---

## Dos cosas que te recomiendo hacer antes de entregar el archivo al agente

1. **Verifica que `abcd_features.py` ya esté implementado** en `preprocessing/src/preprocessing/`. Si no está completo, E4 no se puede entrenar en semana 2 y habría que recortarlo. Con 30 minutos de revisión te ahorras un bloqueo de 3 días.

2. **Asegúrate de tener acceso a una GPU con ≥ 16 GB VRAM** para E3/E4 (el `densenet121_bilstm` con `Flatten` antes de `Dense` pesa más que un DenseNet121 plano). Si la GPU es de 8 GB, hay que bajar `batch_size` a 16 y `E3/E4` puede tardar 8–10 h en lugar de 4–5 h. Ajusta el cronograma si es el caso.

Si quieres, puedo también generar:
- Una **versión de 1 página** (solo §0 + cronograma + reglas) para pegar como "instrucción inicial" al agente.
- Un **checklist imprimible** por semana para que tú verifiques el avance sin leer el MD completo.

Dime cuál te sirve más.