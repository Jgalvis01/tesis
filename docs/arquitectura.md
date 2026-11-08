# Arquitectura del Proyecto — Clasificación de Lesiones Cutáneas (HAM10000)

## 1. Descripción General y Alcance

Este documento consolida la arquitectura de extremo a extremo del proyecto de tesis para la clasificación automatizada de 7 tipos de lesiones cutáneas (incluyendo melanoma) sobre el dataset HAM10000:
1. **Módulo de Preprocesamiento (`preprocessing/`)**: ingesta (imagen única o lote), validación en memoria, curación de metadatos mediante adaptadores multi-dataset (`HAM10000Adapter`, `ISICAdapter`, `PH2Adapter`), deduplicación y pipeline de acondicionamiento de imagen (resize 224×224 con preservación de proporción por `pad`, reducción de ruido con mediana 3×3 + remoción morfológica de vello por top-hat e inpainting, y mejora de contraste CLAHE en espacio LAB).
2. **Módulo de Entrenamiento y Evaluación (`training/`)**: particionado reproducible libre de fuga de datos por `lesion_id` (`StratifiedGroupKFold`), carga en `tf.data` con aumento de datos online determinístico por semilla, entrenamiento en GPU con precisión mixta (`mixed_float16`) para 5 arquitecturas (`densenet121`, `resnet50`, `mobilenetv3`, `densenet121_bilstm`, `cnn_bilstm`), orquestación de suite multi-semilla (`run_suite.py`) y evaluación rigurosa (validación antes de abrir test).
3. **Aplicación web (`web/`, objetivo 4)**: sitio estático (React + TypeScript + Vite, desplegado en Vercel) que ejecuta en el navegador el modelo desplegable de la Fase E2 (MobileNetV3Large, 384 px, semilla 44) exportado a ONNX, con el mismo preprocesamiento replicado en OpenCV.js. Las imágenes no salen del dispositivo. Detalle en [`app_web.md`](app_web.md) y §5.

---

## 2. Estructura del Repositorio

```text
tesis/
├── docs/                       # Documentación técnica, especificaciones y resultados
│   ├── 01_preprocessing.md
│   ├── 02_augmentation.md
│   ├── 03_model_architecture_and_training.md
│   ├── arquitectura.md
│   ├── configuracion.md
│   ├── training.md
│   ├── guia_flujo_entrenamiento.md
│   ├── specs/                  # Especificaciones maestras y guía de replicación
│   └── resultados/             # Informes de diagnóstico, auditoría y suites
├── archive/                    # Código y notebooks históricos fuera del flujo activo
│   ├── notebooks_colab/
│   ├── scripts_diag_E1B/
│   └── legacy_offline_augmentation/
├── preprocessing/              # Pipeline de preprocesamiento de imágenes
│   ├── config/                 # pipeline_config.yaml
│   ├── data/{raw,processed}/   # Datos crudos y PNGs procesados uint8 [0, 255]
│   ├── scripts/                # run_preprocessing.py, run_abcd_extraction.py, run_roi_crop.py
│   ├── src/                    # ingestion, curation, preprocessing, pipeline, io, utils
│   ├── tests/                  # Pruebas unitarias (test_abcd.py)
│   └── README.md
├── web/                        # App web: inferencia en el navegador (React + Vite, Vercel)
│   ├── public/models/          # mobilenetv3_seed44_384.onnx + model_manifest.json
│   ├── src/lib/                # preprocess (OpenCV.js), model (onnxruntime-web), worker, postprocess, files, zip
│   ├── src/components/         # Interfaz
│   ├── tests/                  # Paridad JS ↔ Python, E2E, accesibilidad y rendimiento (Playwright)
│   └── vercel.json             # Cabeceras de seguridad y caché
├── training/                   # Entrenamiento, suite experimental, evaluación y exportación
│   ├── config/
│   │   ├── training_config.yaml
│   │   ├── recipes/            # pretrained_v1.yaml, scratch_v1.yaml
│   │   └── suites/             # main_v1.yaml
│   ├── scripts/                # check_env.py, preflight.py, make_splits.py, check_gate.py, smoke.py, run_suite.py
│   ├── splits/                 # ham10000_grouped_seed42.csv, ham10000_random_seed42.csv
│   ├── src/
│   │   ├── data/               #splits.py, dataset_loader.py, class_weights.py, abcd_scaler.py
│   │   ├── models/             # model_registry.py y 5 builders de arquitecturas
│   │   ├── training/           # trainer.py, callbacks.py, loss_functions.py
│   │   ├── evaluation/         # metrics.py, comparator.py
│   │   └── utils/              # gpu.py, seeds.py, hashing.py
│   ├── tests/                  # Suite de pruebas unitarias e integración
│   ├── train.py                # CLI de entrenamiento individual
│   ├── evaluate.py             # CLI de evaluación independiente
│   ├── export.py               # Exportación para despliegue (.keras, SavedModel, TFLite)
│   └── README.md
└── README.md
```

---

## 3. Arquitectura del Módulo de Preprocesamiento (`preprocessing/`)

### 3.1 Flujo de procesamiento
```text
Entrada (imagen única | carpeta raw/)
        │
        ▼
Ingesta y validación (SingleImageLoader / BatchLoader + Validator)
        │
        ▼
Ejecución paralela por lotes (joblib.Parallel)
        │
        ▼
Motor de preprocesamiento (Orchestrator + StageRegistry)
  1. Resize (224×224, pad/resize/crop)
  2. Denoise (mediana 3×3 + remoción morfológica de vello e inpainting)
  3. Contrast (CLAHE clip_limit=2.0 sobre canal L en LAB)
  4. ROI Segmentation (Otsu, desactivado por defecto)
        │
        ▼
Salida en disco (data/processed/<dataset>/*.png en uint8 [0, 255] + manifest.json)
```

### 3.2 Curación y Adaptadores Multi-Dataset (`src/curation/`)
- **Esquema común:** `image_id`, `label`, `group_id` (`lesion_id`), `source`.
- **Adaptadores (`HAM10000Adapter`, `ISICAdapter`, `PH2Adapter`):** desacoplan el formato nativo de cada dataset del resto del pipeline.
- **Fuente única de particiones:** la generación y validación de splits reside exclusivamente en `training/src/data/splits.py` (`ham10000_grouped_seed42.csv` y `ham10000_random_seed42.csv`).

### 3.3 Contrato de normalización entre `preprocessing/` y `training/`
Las imágenes procesadas se almacenan siempre como PNG `uint8` en el rango `[0, 255]`. Nunca se guarda en disco una normalización específica de backbone (ya que `DenseNet121` usa modo Torch `[-2.12, 2.65]`, `ResNet50` usa modo Caffe BGR `[-124, 151]`, `MobileNetV3Large` incluye reescalado interno y espera `[0, 255]`, y `CNN-BiLSTM` usa `tf.image.per_image_standardization`). La función `preprocess_fn` correspondiente se aplica on-the-fly dentro de `DatasetLoader`.

---

## 4. Arquitectura del Módulo de Entrenamiento (`training/`)

### 4.1 Pipeline de datos (`DatasetLoader`)
1. Lee exclusivamente desde `preprocessing/data/processed/` y cruza contra el CSV de split persistido (`splits/ham10000_grouped_seed42.csv`). Rechaza explícitamente cualquier ruta que provenga de `raw` o de directorios de variantes offline.
2. Orden del pipeline `tf.data`:
   `lectura PNG → cache → shuffle (solo train) → batch → aumento online (solo train) → float32 → preprocess_fn → sample_weight (solo train) → prefetch(2)`.
3. **Aumento online (solo train):** flips horizontal y vertical, rotación aleatoria en `[-20°, +20°]` con `fill_mode="reflect"`, zoom `±10%`, brillo `±0.15`, contraste `[0.85, 1.15]`, sin alteración de tono (`hue`). Validación y test son estrictamente determinísticos y sin aumento.
4. **Compensación de desbalance:** pesos por muestra en modo `sqrt_balanced` (`w_c = (N / (C · N_c))^0.5`) combinados con `SparseCategoricalCrossentropy`.

### 4.2 Modelos y Recetas
- **Modelos preentrenados (`pretrained_v1.yaml` — receta r3):** `densenet121`, `resnet50`, `mobilenetv3`, `densenet121_bilstm`.
  - **Fase 1 (Cabezal):** backbone congelado, `Adam(lr=3e-4, clipnorm=1.0)`, hasta 15 épocas (`EarlyStopping` patience 5 sobre `val_macro_f1` en `mode="max"`).
  - **Fase 2 (Fine-tuning):** descongelado completo del backbone excepto capas `BatchNormalization` (`bn_trainable=False`), recompilación con `cosine_warmup` (`1e-5 → 5e-5` en 2 épocas, decaimiento coseno a `1e-6` hasta época 40), `EarlyStopping(patience=15, start_from_epoch=20, monitor="val_macro_f1", mode="max")`.
- **Modelo desde cero (`scratch_v1.yaml`):** `cnn_bilstm` (5 bloques Conv-BN-ReLU-MaxPool + cabeza BiLSTM sobre 49 tokens espaciales de dimensión 256), `Adam(clipnorm=1.0)` con `cosine_warmup` (`1e-5 → 1e-3` en 3 épocas, decaimiento a `1e-5` en 100 épocas).

### 4.3 Evaluación y Gobernanza del Conjunto de Test
- La evaluación por defecto utiliza `argmax` puro.
- Ninguna decisión de hiperparámetros, arquitectura, umbral de operación de melanoma (`mel_threshold`), TTA o corrección de priors utiliza el conjunto de test.
- La Fase E bloquea la apertura del conjunto de test hasta que las 15 corridas de la suite (`5 arquitecturas × 3 semillas`) hayan concluido, el repositorio tenga el tag `suite-main-v1-frozen` en `HEAD` y los puntos de operación hayan sido fijados usando únicamente `val_probs.npy`.

---

## 5. Aplicación web (`web/`)

### 5.1 Sustitución del backend Python por inferencia en el navegador
El anteproyecto preveía un backend Python (Flask/FastAPI) que recibiera las imágenes y ejecutara el modelo. Se sustituye por **inferencia 100 % en el navegador**, servida como sitio estático en Vercel (Adenda v8.0). Motivos:
- Las funciones de Vercel limitan el cuerpo de cada petición a **4.5 MB**, insuficiente para cargas de varias imágenes o ZIP.
- TensorFlow no cabe en el límite de tamaño de las funciones de Vercel.
- Privacidad: las imágenes clínicas no salen del dispositivo del usuario.

### 5.2 Flujo
```text
Archivo / varios / carpeta / ZIP (JSZip, límites 500 imágenes y 500 MB)
        │  normalización y filtros (files.ts, zip.ts)
        ▼
Web Worker de inferencia (módulo ES)
  decodificación (createImageBitmap, orientación EXIF) → RGB
  preprocesamiento OpenCV.js 5.0 (idéntico a preprocessing/src: pad+INTER_AREA 384 → mediana 3 → vello → CLAHE)
  ONNX (onnxruntime-web 1.31, WASM SIMD, hilos con aislamiento de origen) → softmax (7)
        ▼
Hilo principal: calibración T = 3.2933 → umbral MEL del modo (0.11 alta sensibilidad / 0.20 equilibrado)
  → tabla, detalle, exportación CSV/JSON
```

### 5.3 Trazabilidad con la tesis
- El ONNX se exporta del `last_model.keras` de `suite_main_v2/mobilenetv3/seed44` (tag `suite-main-v2-frozen`) sin mixed precision y reproduce el preregistro de la Fase E2 en val (`docs/resultados/app_web_export.json`).
- La paridad JS ↔ Python es idéntica bit a bit en todas las etapas del preprocesamiento en Chromium y Firefox (`docs/resultados/app_web_paridad.md`).
- La temperatura y los umbrales se leen del preregistro; no se recalibran.

---

## 6. Historial de cambios

- **2026-11-08:** Añadida la aplicación web (Adenda v8.0): inferencia en el navegador con ONNX y OpenCV.js en lugar del backend Python (Flask/FastAPI) del anteproyecto, por los límites de Vercel (4.5 MB por petición; TensorFlow no cabe en sus funciones) y por privacidad. Nueva carpeta `web/` y documento [`app_web.md`](app_web.md).

- **2026-10-26:** Fusionado `preprocessing/ARQUITECTURA.md` en este documento. Archivados notebooks de Colab, motor de aumento offline (`archive/legacy_offline_augmentation/`), `split_generator.py` y `focal_loss.py`. Documentada la arquitectura unificada de 5 modelos, la receta `pretrained_v1` (r3), la receta `scratch_v1` y la gobernanza de las Fases C–E. Aclarado que el resultado histórico de test de E1_B (`accuracy=0.5947`, `MEL recall=0.8365`) provino de un umbral `mel_threshold=0.17` activo por defecto y que el muestreo balanceado (`r6`) colapsó y fue retirado.
- **2026-10-22:** Documentada la ejecución real de E1_B y el uso de 10.015 imágenes procesadas con augmentación online.
- **2026-10-21:** Documentados los splits persistidos por lesión/imagen, el pipeline original-only, la selección por Macro-F1 y las arquitecturas CNN-BiLSTM.
- **2026-09-29:** Creación del documento tras migración a GPU NVIDIA local.
