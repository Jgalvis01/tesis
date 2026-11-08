# Aplicación web de detección de melanoma (Adenda v8.0)

> Documento en construcción. Las secciones de arquitectura, pruebas y despliegue se completan en las fases siguientes de la Adenda v8.0.

## Preprocesamiento

Especificación extraída del código real (`preprocessing/src/`) y de `preprocessing/config/pipeline_config_384.yaml`, que generaron las imágenes de entrenamiento, validación y test del modelo desplegable (MobileNetV3Large, 384 px, semilla 44). La réplica en el navegador (`web/src/lib/preprocess.ts`) debe cumplir esta tabla.

Fuentes: `scripts/run_preprocessing.py` → `ingestion/single_image_loader.py` → `pipeline/orchestrator.py` → `preprocessing/resize.py`, `preprocessing/denoise.py`, `preprocessing/contrast.py` → `io/writers.py`.

| # | Etapa | Espacio de color | Operación exacta (OpenCV) | Parámetros |
|---|---|---|---|---|
| 0 | Decodificación | BGR → **RGB** | `cv2.imread(path)` (IMREAD_COLOR, 8 bits, 3 canales, aplica la orientación EXIF) y después `cv2.cvtColor(img, COLOR_BGR2RGB)` | JPEG de HAM10000 (600×450) |
| 1 | Redimensionado con padding (`aspect_ratio_strategy: pad`) | RGB | `scale = min(384/w, 384/h)`; `new_w = int(w·scale)`, `new_h = int(h·scale)` (truncado); `cv2.resize(img, (new_w, new_h), interpolation=INTER_AREA)`; `cv2.copyMakeBorder(..., BORDER_CONSTANT, value=[0,0,0])` con `top = (384−new_h)//2`, `bottom = 384−new_h−top`, `left = (384−new_w)//2`, `right = 384−new_w−left` | Salida 384×384. Padding **negro constante (0, 0, 0)**. Para 600×450: 384×288 y franjas de 48 px arriba y abajo |
| 2a | Filtro de mediana | RGB | `cv2.medianBlur(img, 3)` | Kernel 3 (`median_kernel_size: 3`) |
| 2b | Eliminación de vello: máscara | RGB → gris | `gray = cv2.cvtColor(img, COLOR_RGB2GRAY)`; `kernel = cv2.getStructuringElement(MORPH_CROSS, (17, 17))`; `bh = cv2.morphologyEx(gray, MORPH_BLACKHAT, kernel)`; `_, mask = cv2.threshold(bh, 10, 255, THRESH_BINARY)` | Elemento estructurante en **cruz 17×17**; umbral **10** (binario, > 10 → 255) |
| 2c | Eliminación de vello: inpainting | RGB (3 canales) | `cv2.inpaint(img, mask, 1, INPAINT_TELEA)` | Radio **1**, método **Telea** |
| 3 | CLAHE | RGB → **LAB** (8 bits) → RGB | `lab = cv2.cvtColor(img, COLOR_RGB2LAB)`; `clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))`; se aplica **solo al canal L**; `cv2.merge((L', a, b))`; `cv2.cvtColor(lab, COLOR_LAB2RGB)` | `clipLimit` **2.0**, `tileGridSize` **8×8** |
| — | Iluminación, ROI, normalización | — | Desactivadas en la configuración (`illumination_correction: false`, `roi_segmentation.active: false`, `normalize.active: false`) | — |
| 4 | Escritura | RGB → BGR | `cv2.imwrite(..., cv2.cvtColor(img, COLOR_RGB2BGR))` en PNG (sin pérdida) | uint8 |

### Entrada de la red

- Carga en entrenamiento y evaluación (`training/src/data/dataset_loader.py`): `tf.io.decode_png(channels=3)` → **RGB uint8** de 384×384 (sin redimensionado adicional, porque ya mide 384×384) → `tf.cast(float32)`.
- `preprocess_fn` es la identidad (`training/src/models/mobilenetv3_builder.py`): la red recibe **RGB float32 en [0, 255]**.
- El reescalado a [−1, 1] está **dentro del grafo** (`MobileNetV3Large(include_preprocessing=True)`).
- Salida: softmax de 7 clases en el orden `akiec, bcc, bkl, df, mel, nv, vasc` (`CLASS_ORDER` en `dataset_loader.py`; `mel` = índice 4).

### Versiones

- `opencv-python` del entorno de referencia de la app web: **5.0.0.93** (`requirements.txt` pide `>=4.7.0`; el laboratorio no registró la versión exacta). La reproducción de las métricas de val del preregistro con las imágenes regeneradas (Fase 1, paso 4) valida esta elección.
- OpenCV.js para el navegador: **5.0.x**, la misma versión mayor y menor.

### Regeneración del preprocesamiento de val (Fase 0)

Las 1,431 imágenes de val de `training/splits/ham10000_grouped_seed42.csv` se copian a `local_assets/val_raw/` y se procesan con el código sin modificar:

```bash
cd preprocessing
python scripts/run_preprocessing.py ../local_assets/val_raw --config config/pipeline_config_384.yaml
# → preprocessing/data/processed_384/ham10000/  (1,431 PNG de 384×384)
```

**Validación frente al laboratorio.** Las probabilidades del modelo original (mixed precision, en CPU) sobre el val regenerado se compararon con las del laboratorio (`suite_main_v2/phase_e2/val_repredicted/mobilenetv3_seed44_val_probs.npy`, respaldo `modelos_main_v2_384.tar`). El orden de las filas del laboratorio no es reproducible: sale de `rglob` sobre el sistema de archivos de Linux. Por eso se emparejan por contenido, con una asignación óptima L1 dentro de cada clase. Resultados: mediana del máximo |Δp| por imagen = 2.3×10⁻⁶ y `argmax` igual en 1,429/1,431. Con OpenCV 5.0 el preprocesamiento reproduce el del laboratorio.

## Exportación

Script: `training/scripts/export_web_model.py`. Reporte versionado: [`docs/resultados/app_web_export.json`](resultados/app_web_export.json).

1. **Sin mixed precision.** El `.keras` (SHA-256 `d91001044039…3f6d21`) tiene 190 capas en `mixed_float16`. Se fija la política `float32`, se reconstruye la red con `mobilenetv3_builder.build((384, 384, 3), 7)` y se copian los 266 tensores de pesos.
2. **Exportación.** Funcionó la primera vía, `keras.Model.export(format="onnx")` de Keras 3.15.1 (tf2onnx 1.17 por debajo): opset 17, entrada `image` `[N, 384, 384, 3]` float32 con N dinámico, salida `[N, 7]` softmax, 12.9 MB. La exportación no es determinista byte a byte (el SHA-256 cambia entre ejecuciones con la misma paridad), así que la referencia es el SHA-256 del ONNX versionado, registrado en `model_manifest.json`.
3. **Paridad Keras float32 ↔ ONNX** (onnxruntime 1.31.1, CPU, 1,431 imágenes de val): |Δp| máximo = 4.5×10⁻⁵ (límite 1×10⁻⁴) y `argmax` idéntico en 1,431/1,431.

### Criterio del paso 1 (float32 frente al original)

El criterio inicial de la Adenda v8.0 §2.1 (|Δp_mel| ≤ 0.01 en ≥ 99% de las imágenes) **se sustituyó antes de exportar porque el propio modelo original no lo cumple entre equipos; el criterio sustituto compara contra esa reproducibilidad medida** (decisión de la PARADA 1, opción A). El float32 se acepta si cumple las cuatro condiciones:

1. `argmax` igual al original en ≥ 99.5%.
2. **Texto definitivo:** p99 y máximo de |Δp_mel| de float32 ↔ original **en el mismo equipo** ≤ p99 y máximo de original CPU ↔ original GPU × 1.1. Así se aísla el error de conversión (en el mismo equipo solo cambia la precisión) y se compara con el ruido que el original ya tiene al cambiar de equipo.
3. La decisión de melanoma (probabilidades calibradas) cambia en ≤ 0.5% de las imágenes de val en cada modo.
4. El paso 4 (reproducción del preregistro con el ONNX) se cumple con sus tolerancias originales. Es el criterio decisivo.

> **Nota de redacción.** La primera redacción de la condición 2 decía por error «float32 ↔ original (GPU del laboratorio)». Se corrigió por coherencia con las cifras que citaba (p99 0.024, máximo 0.059), que son las del mismo equipo. La comparación float32 ↔ GPU suma el error de conversión y el ruido entre equipos y los compara con uno solo de ellos, así que no aísla la conversión. Con esa lectura literal el criterio **no se cumple** (p99 0.0317 > 0.0294; máximo 0.107 > 0.097). Se deja aquí a la vista.

| Comparación de \|Δp_mel\| (sin calibrar, 1,431 imágenes de val) | p99 | Máximo | ≤ 0.01 |
|---|---|---|---|
| float32 ↔ original, mismo equipo (CPU) | 0.0236 | 0.0587 | 95.7% |
| Original CPU ↔ original GPU del laboratorio (ruido entre equipos) | 0.0267 | 0.0880 | 95.7% |
| float32 ↔ original GPU del laboratorio (lectura literal, informativa) | 0.0317 | 0.1071 | 95.5% |
| GPU ↔ GPU: guardado vs re-predicho en el laboratorio (preregistro; máximo sobre todas las clases) | — | 0.0259 | — |

Límites de la condición 2: p99 ≤ 0.0294 y máximo ≤ 0.0968.

| Condición | Resultado | |
|---|---|---|
| 1. `argmax` igual | 99.93% (1 imagen distinta) | ✅ |
| 2. Error de conversión ≤ ruido entre equipos × 1.1 | p99 0.0236 ≤ 0.0294; máximo 0.0587 ≤ 0.0968 | ✅ |
| 3. Cambio de la decisión de melanoma | 2/1,431 (0.14%) en equilibrado y 2/1,431 en alta sensibilidad | ✅ |
| 4. Reproducción del preregistro | Ver la tabla siguiente | ✅ |

### Reproducción del preregistro con el ONNX (val, T = 3.2933)

| Métrica | Registrado | ONNX | Δ | Tolerancia |
|---|---|---|---|---|
| Macro-F1 `argmax` | 0.7339 | 0.7331 | −0.0008 | ±0.005 |
| Equilibrado (t = 0.20): sensibilidad MEL | 0.7170 | 0.7107 | −0.0063 | ±0.01 |
| Equilibrado: especificidad MEL | 0.9151 | 0.9143 | −0.0008 | ±0.01 |
| Equilibrado: accuracy | 0.8253 | 0.8246 | −0.0007 | ±0.01 |
| Alta sensibilidad (t = 0.11): sensibilidad MEL | 0.8113 | 0.8113 | 0.0000 | ±0.01 |
| Alta sensibilidad: especificidad MEL | 0.8349 | 0.8365 | +0.0016 | ±0.01 |
| Alta sensibilidad: accuracy | 0.7750 | 0.7764 | +0.0014 | ±0.01 |

La temperatura y los umbrales del manifiesto se leen del preregistro y no se recalibran.

### Regenerar el ONNX

```bash
cd training
python scripts/export_web_model.py --keras ../local_assets/mobilenetv3_seed44_384_DESPLEGABLE.keras
# Necesita: preprocessing/data/processed_384/ham10000/ (val regenerado) y
#           local_assets/lab_ref/suite_main_v2/phase_e2/val_repredicted/ (del respaldo modelos_main_v2_384.tar)
# Escribe:  web/public/models/mobilenetv3_seed44_384.onnx, web/public/models/model_manifest.json,
#           docs/resultados/app_web_export.json
python -m pytest tests/test_export_web_model.py
```

`--diagnostic` sigue con los pasos 2 a 4 aunque falle el paso 1, para reportarlos; en ese modo no escribe en `web/`.
