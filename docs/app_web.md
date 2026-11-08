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
