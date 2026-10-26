# Auditoría Técnica Fase B (B1–B14)

Fecha: 2026-10-26  
Entorno verificado: NVIDIA RTX A4000 (16 GB), Python 3.12.3, TensorFlow 2.21.0, Keras 3.15.1 (`training/venv`).

---

## 1. Tabla de verificación (B1–B14)

| Fila | Aspecto | Estado | Corrección aplicada y evidencia |
|---|---|---|---|
| **B1** | Splits CSV agrupado y aleatorio | **Cumple** | Se verificó `splits.py` (`make_grouped_split`, `make_random_split`, `validate_split`, `load_or_create_split`) sobre `splits/ham10000_grouped_seed42.csv` (10 015 imágenes, 7 470 lesiones, intersección `lesion_id` entre splits = `0`) y `splits/ham10000_random_seed42.csv`. El `split_hash` (SHA-256) y conteos por split/clase se registran en `run_config.json`. **Tests:** `tests/test_splits.py` (4/4 pass). |
| **B2** | Dataset loader: solo `processed/` y aumento en línea | **Corregido y verificado** | `DatasetLoader.__init__` valida que `data_dir` no apunte a `raw/` ni a variantes offline pre-aumentadas. Orden exacto del grafo `tf.data`: `from_tensor_slices → map(_load_png) → cache() → shuffle(len, seed, reshuffle_each_iteration=True) → batch(B) → map(_augment_batch) [solo train] → map(cast float32) → map(preprocess_fn) → map(_attach_sample_weight) [solo train] → prefetch(2)`. Val y test no barajan ni aumentan ni llevan `sample_weight`. **Tests:** `tests/test_dataset.py` (2/2 pass). |
| **B3** | Aumento en línea seguro para dermatoscopia | **Corregido y verificado** | Se implementó en `DatasetLoader._augment_batch` volteo horizontal y vertical aleatorio, rotación `±20°` y zoom `±10%` con `fill_mode='REFLECT'` (`tf.raw_ops.ImageProjectiveTransformV3`), brillo `±0.15` y contraste `[0.85, 1.15]` con recorte a `[0, 255]`, sin alteración de matiz (`hue`). **Tests:** `tests/test_dataset.py`. |
| **B4** | Pesos de clase (`none`, `balanced`, `sqrt_balanced`) | **Cumple** | `class_weights.py` implementa `compute_class_weights` y `weights_vector` con normalización $\frac{1}{K}\sum_c w_c = 1$. Sobre train agrupado (`seed=42`): `nv=0.2063, mel=1.2943, bkl=1.2962, bcc=2.7798, akiec=4.3652, vasc=10.1237, df=12.4345` en `balanced` y `nv=0.3358, mel=0.8408, bkl=0.8414, bcc=1.2320, akiec=1.5439, vasc=2.3508, df=2.6054` en `sqrt_balanced`. **Tests:** `tests/test_class_weights.py` (2/2 pass). |
| **B5** | Pérdida: solo CE con `sample_weight` | **Corregido y verificado** | Se archivó `FocalLoss` en `archive/focal_loss.py` y se simplificó `training/src/training/loss_functions.py` a `SparseCategoricalCrossentropy`. Los pesos por clase entran exclusivamente como tercer elemento `(x, y, sample_weight)` del `tf.data.Dataset` de train. |
| **B6** | Callbacks: `ValMacroMetrics` primero y sin `mode="auto"` | **Corregido y verificado** | `build_callbacks` inserta `ValMacroMetrics` en el índice `0` de la lista de callbacks, fuerza `mode="max"` explícito para métricas en `MAX_METRICS` (`val_macro_f1`, `val_bal_acc`, `val_mel_recall`, `val_accuracy`) y rechaza `mode="auto"` con `ValueError`. Registra `[ValMacroMetrics] epoch=... val_macro_f1=... val_bal_acc=... val_mel_recall=...`. **Tests:** `tests/test_callbacks.py` (3/3 pass). |
| **B7** | Schedule `cosine_warmup` por paso y transición Fase 1 → Fase 2 | **Corregido y verificado** | `CosineWarmupSchedule` hereda de `LearningRateSchedule` con serialización completa. `Trainer.train()` recarga `phase1/best_model.keras` si existe antes de iniciar Fase 2 y aplica `freeze_head_steps = warmup_epochs * steps_per_epoch` durante el calentamiento de Fase 2 antes de descongelar el cabezal para el resto de la fase. **Tests:** `tests/test_schedule.py` (1/1 pass). |
| **B8** | Descongelado selectivo (`all_except_bn`) y conteo de parámetros | **Corregido y verificado** | Los 4 builders preentrenados (`densenet121`, `resnet50`, `mobilenetv3`, `densenet121_bilstm`) exponen `get_unfreeze_prefix() == "all_except_bn"` y `get_unfreeze_config(model, bn_trainable=False)`. En `DenseNet121` Fase 2 con `bn_trainable=False`: `trainable_params = 7,134,407` y `non_trainable_params = 152,000` (`> 5,000,000`), y con `bn_trainable=True`: `7,218,055` (`+83,648` parámetros de BN). `Trainer` registra `[Phase 2] trainable_params=... non_trainable_params=... bn_layers_frozen=...`. **Tests:** `tests/test_models.py` (6/6 pass). |
| **B9** | Preprocesamiento por backbone | **Corregido y verificado** | Se verificó la correspondencia exacta de cada arquitectura con su rango esperado tras `preprocess_fn`: `densenet121` y `densenet121_bilstm` en `[-2.12, 2.64]` (modo torch), `resnet50` en `[-123.68, 151.06]` (modo caffe BGR), `mobilenetv3` en `[0.0, 255.0]` con `include_preprocessing=True` interno, y `cnn_bilstm` con `tf.image.per_image_standardization` (media `≈ 0`, std `≈ 1`). **Tests:** `tests/test_preprocess.py` (4/4 pass). |
| **B10** | Evaluación (`argmax` puro por defecto y artefactos de salida) | **Corregido y verificado** | `evaluate_model` predice en una sola pasada sobre el dataset sin `shuffle`, evalúa por defecto con `argmax` puro (`mel_threshold=None, tta=0, prior_alpha=0.0`), persiste `{split}_probs.npy` y `{split}_labels.npy`, matriz de confusión, reporte por clase y registra en `summary.json` `checkpoint_path`, `mel_threshold`, `tta` y `prior_alpha`. **Tests:** `tests/test_metrics.py` (2/2 pass). |
| **B11** | Gate de validación sin cambios de umbral | **Corregido y verificado** | `training/scripts/check_gate.py` evalúa `accuracy >= 0.80`, `macro_f1 >= 0.65`, `balanced_accuracy >= 0.65` y `mel_sensitivity >= 0.65`, usando las métricas de validación (o `summary.json`) e informando cada criterio fallido con código de salida `0`/`1`. **Tests:** `tests/test_gate.py` (3/3 pass). |
| **B12** | Trazabilidad en `run_config.json` | **Corregido y verificado** | `train.py` guarda `run_config.json` antes de entrenar con `git_commit`, `git_dirty`, `command_line`, `python_version`, `tf_version`, `keras_version`, `gpu_name`, `mixed_precision_policy`, `split_csv`, `split_hash`, `split_counts`, `label_map`, `class_weights_mode`, `class_weights`, `trainable_params_per_phase` y `non_trainable_params_per_phase`. **Tests:** `tests/test_run_config.py` (1/1 pass). |
| **B13** | Sobreajuste controlado en 64 imágenes (`@pytest.mark.slow`) | **Cumple** | Las 5 arquitecturas alcanzan `accuracy >= 0.95` en `<= 50` épocas sobre 64 imágenes reales de train sin aumento ni pesos de clase (`tests/test_overfit.py`). |
| **B14** | Prueba de humo en 256 imágenes (`scripts/smoke.py`) | **Cumple** | Las 5 arquitecturas completan 2 épocas con el pipeline completo sobre 256 imágenes de train y 64 de val, reduciendo la pérdida en la época 2 y ejecutando `ValMacroMetrics` sin errores. |

---

## 2. Resultados de B13 — Sobreajuste en 64 imágenes (`tests/test_overfit.py`)

Comando ejecutado: `pytest -m slow tests/test_overfit.py -v`

| Arquitectura | Épocas hasta `>= 0.95` (máx. 50) | Train Accuracy inicial → final | Train Loss inicial → final | Estado |
|---|---:|---:|---:|---|
| `densenet121` | 29 | `0.9688` | `2.5286 → 0.1484` | **PASS** |
| `resnet50` | 19 | `0.9844` | `2.1930 → 0.0628` | **PASS** |
| `mobilenetv3` | 21 | `0.9688` | `2.5874 → 0.0978` | **PASS** |
| `densenet121_bilstm` | 12 | `0.9531` | `2.0093 → 0.2654` | **PASS** |
| `cnn_bilstm` | 19 | `0.9531` | `3.2957 → 0.2110` | **PASS** |

---

## 3. Resultados de B14 — Prueba de humo en 256 imágenes (`scripts/smoke.py`)

Comando ejecutado: `python training/scripts/smoke.py`

| Arquitectura | Loss Época 1 | Loss Época 2 | Bajó Loss | `val_macro_f1` (Época 2) | Tiempo (s) | Estado |
|---|---:|---:|---|---:|---:|---|
| `densenet121` | `3.6903` | `2.9050` | Sí | `0.2337` | `58.8` | **PASS** |
| `resnet50` | `3.9695` | `2.8515` | Sí | `0.3009` | `27.6` | **PASS** |
| `mobilenetv3` | `3.8591` | `3.2469` | Sí | `0.2141` | `35.3` | **PASS** |
| `densenet121_bilstm` | `3.4033` | `2.7583` | Sí | `0.1468` | `25.0` | **PASS** |
| `cnn_bilstm` | `4.5618` | `3.2420` | Sí | `0.0352` | `5.5` | **PASS** |

---

## 4. Resumen de ejecución de la suite de pruebas (`pytest`)

- **GPU (`pytest -m "not slow" -v`):** `31 passed in 19.86s`
- **CPU (`CUDA_VISIBLE_DEVICES=-1 pytest -m "not slow" -q`):** `31 passed in 16.43s`
- **GPU Overfit (`pytest -m slow tests/test_overfit.py -v`):** `5 passed`
- **GPU Smoke (`python scripts/smoke.py`):** `SMOKE TEST PASSED (all 5 architectures)`
