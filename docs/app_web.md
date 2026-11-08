# Aplicación web de detección de melanoma (Adenda v8.0)

Objetivo 4 de la tesis: una aplicación web que recibe una imagen, varias, una carpeta (con subcarpetas) o un ZIP y devuelve, para cada imagen, la sospecha de melanoma según el modelo seleccionado en la Fase E2 (MobileNetV3Large, 384 px, semilla 44, T = 3.2933; umbrales 0.20 equilibrado y 0.11 alta sensibilidad). Es un sitio estático desplegado en Vercel. **La inferencia ocurre en el navegador y las imágenes no salen del dispositivo.**

Código: [`web/`](../web/) · Instalación y comandos: [`web/README.md`](../web/README.md).

## Arquitectura

```text
 Archivo · varios · carpeta (webkitdirectory / arrastrar) · ZIP (JSZip)
        │  files.ts / zip.ts: extensiones .jpg .jpeg .png .bmp .webp; ignora ocultos, __MACOSX, Thumbs.db y
        │  .DS_Store; rechaza con motivo (extensión, vacío, duplicado, ruta «..», ZIP anidado); ≤ 500 imágenes y 500 MB
        ▼
 ┌─────────────────────── Web Worker de inferencia (módulo ES) ───────────────────────┐
 │ decodificación: createImageBitmap (orientación EXIF, sin gestión de color)          │
 │        → RGBA → RGB (se descarta el alfa)                                           │
 │ preprocesamiento (OpenCV.js 5.0, preprocess.ts): pad negro + INTER_AREA a 384 →     │
 │        mediana 3 → vello (black-hat cruz 17×17, umbral 10, inpaint Telea r = 1) →     │
 │        CLAHE 2.0 / 8×8 sobre L de LAB → RGB float32 [0, 255]                         │
 │ ONNX (onnxruntime-web 1.31, WASM SIMD; hilos si crossOriginIsolated) → softmax (7)  │
 └────────────────────────────────────────────────────────────────────────────────────┘
        ▼
 Hilo principal (postprocess.ts): p_cal = softmax(log(max(p, 1e-12)) / T)
        → mel si p_cal[mel] ≥ t (t del modo); si no, argmax de las otras 6 → top-3, baja confianza (< 0.40)
        → tabla, detalle, CSV / JSON / impresión. Cambiar de modo no vuelve a inferir.
```

### Por qué en el navegador

Sustituye al backend Python (Flask/FastAPI) del anteproyecto (ver [`arquitectura.md`](arquitectura.md) §5.1):

- Las funciones de Vercel limitan cada petición a **4.5 MB**, insuficiente para cargas de varias imágenes o un ZIP.
- TensorFlow no cabe en el límite de tamaño de las funciones de Vercel.
- Las imágenes clínicas no salen del dispositivo del usuario.

### Decisiones de implementación

| Decisión | Motivo |
|---|---|
| **Worker de módulo ES** (`worker.format: "es"`), no clásico | El servidor de desarrollo de Vite solo sirve workers como módulos. OpenCV.js 5.0 (UMD) se carga con `import()` dinámico: sin `module` ni `window`, se registra en `globalThis.cv` como una Promise. onnxruntime-web se carga con su build ESM `ort.wasm.min.mjs`. Las URL se pasan absolutas porque Vite reescribe en desarrollo los `import()` de rutas que empiezan por `/`. |
| **Rutas versionadas** `/vendor/ort/1.31.1/` y `/vendor/opencv/5.0.0/` (en lugar de `/vendor/ort/`) | Permiten caché larga `immutable` sin servir versiones viejas tras una actualización. `scripts/copy-vendor.mjs` las copia desde `node_modules` en `postinstall`, `predev` y `prebuild`. Nada se carga desde un CDN. |
| **Solo WASM**, sin WebGPU | El modelo es pequeño (13 MB) y WASM cumple holgadamente el tiempo objetivo; WebGPU añadiría variabilidad entre equipos y otra paridad que verificar. |
| **Modelo por URL con el SHA-256** (`?sha256=<16 hex>`) y verificación del SHA-256 completo antes de crear la sesión | Caché `immutable` sin riesgo de servir un modelo distinto del que declara el manifiesto. |
| **Una imagen a la vez** en el worker | Memoria acotada y cancelación entre imágenes. Cada `cv.Mat` se libera en un `finally`. |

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

## Fixtures de paridad (Fase 2)

`training/scripts/make_parity_fixtures.py` toma una muestra estratificada de **120 imágenes crudas de train** (semilla 42; mínimo 10 por clase y el resto en proporción a la frecuencia: akiec 12, bcc 13, bkl 15, df 11, mel 15, nv 43, vasc 11). En `web/tests/fixtures/` (fuera del repositorio por la licencia CC BY-NC de HAM10000) guarda el original, la salida de cada etapa (decodificación, redimensionado, mediana, vello, CLAHE) obtenida con las funciones reales de `preprocessing/src`, y `fixtures.json` con las probabilidades crudas y calibradas del ONNX y la decisión en los dos modos. Comprueba que la última etapa coincide píxel a píxel con `Orchestrator.process_image`.

```bash
cd training
python scripts/make_parity_fixtures.py      # necesita preprocessing/data/raw/ham10000/ y el ONNX
```

## Paridad JS ↔ Python (Fase 3)

Reportes: [`resultados/app_web_paridad.md`](resultados/app_web_paridad.md) (Chromium, criterio) y [`resultados/app_web_paridad_firefox.md`](resultados/app_web_paridad_firefox.md) (informativo). **Idéntica bit a bit** en todas las etapas y en los 120 fixtures; decisiones de melanoma iguales al 100 % en los dos modos; |Δp_cal[mel]| máx. 6.6×10⁻⁶. El reporte incluye la paridad aislada por etapa y un control negativo que comprueba que la prueba detecta diferencias.

## Seguridad

Cabeceras de §5.4 en todo el sitio (`web/vercel.json` y `vite preview`, definidas una sola vez en `web/security-headers.ts`):

- `Cross-Origin-Opener-Policy: same-origin` y `Cross-Origin-Embedder-Policy: require-corp` → `crossOriginIsolated`, necesario para los hilos de WASM.
- `Content-Security-Policy: default-src 'self'; script-src 'self' 'wasm-unsafe-eval'; worker-src 'self' blob:; img-src 'self' blob: data:; style-src 'self' 'unsafe-inline'; connect-src 'self'`.
- `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`.
- Sin analítica, sin cookies y sin envío de datos a terceros. Todos los recursos (modelo, WASM, OpenCV.js) se sirven desde el propio sitio.

### CSP del worker (decisión de la PARADA 3, opción A)

**Motivo.** OpenCV.js genera código con `new Function` (el `craftInvokerFunction` de embind) y `'wasm-unsafe-eval'` no lo cubre. Con la CSP estricta el worker no arranca. Chromium: «Evaluating a string as JavaScript violates the following Content Security Policy directive». Firefox: «call to Function() blocked by CSP».

**Solución.** Solo la respuesta del script del worker (`/assets/inference.worker-*.js`) lleva:

```text
default-src 'self'; script-src 'self' 'wasm-unsafe-eval' 'unsafe-eval'; connect-src 'self'; worker-src 'self' blob:
```

y el resto de cabeceras de seguridad iguales. El documento (`index.html`) y todos los demás recursos conservan la CSP estricta. En `vercel.json` la regla del worker va **después** de la regla global (si dos reglas fijan la misma cabecera, se aplica la última).

**Por qué se limita al worker.** El worker no tiene acceso al DOM, no puede conectarse fuera del sitio (`connect-src 'self'`) y solo procesa archivos locales que el usuario elige. Un `eval` en ese contexto no puede leer ni modificar la página ni exfiltrar datos.

**Verificación automática.** `web/tests/e2e.spec.ts` (Chromium y Firefox) comprueba que la CSP de `index.html` no contiene `'unsafe-eval'`, que la del worker sí, y que la app carga el modelo y procesa una imagen sin errores de CSP en la consola. `web/security-headers.test.ts` comprueba que `vercel.json` declara las mismas cabeceras que `vite preview` y que solo el worker recibe `'unsafe-eval'`.

**Mejora futura (opción B).** Recompilar OpenCV.js 5.0 con `-sDYNAMIC_EXECUTION=0` para eliminar `new Function`, volver a la CSP estricta también en el worker y repetir la paridad.

## Interfaz (Fase 4)

Todo en español:

- Encabezado con el nombre y el enlace a «Acerca del modelo», y aviso permanente.
- Zona de carga única con cuatro botones y arrastrar y soltar (carpetas con `webkitGetAsEntry`), aviso de imágenes dermatoscópicas y resumen de válidas y rechazadas con su motivo.
- Selector de modo (alta sensibilidad por defecto) con las cifras de test del manifiesto.
- Progreso con tiempo estimado, cancelación y estado de carga del modelo.
- Resultados: resumen, tabla ordenable y filtrable (50 filas por página; tarjetas en móvil), detalle (original, preprocesada y una barra por clase con el umbral activo), exportación CSV/JSON y versión para imprimir.
- **Columna «Clasificación»:** muestra la clase que da la regla del modo activo (`mel` si p_cal[mel] ≥ t; si no, `argmax` de las otras 6). Es la clase con la que se calcularon las métricas de la tesis para cada modo, así que la app y la tesis dicen lo mismo. Se recalcula al cambiar de modo. La clase con mayor probabilidad calibrada aparece en el detalle («Clase con mayor probabilidad»). Antes, la tabla mostraba esa clase, y una fila podía decir «Sospecha: Sí» junto a «Nevo melanocítico».
- Exportación: el CSV y el JSON incluyen `clasificacion_regla` (y su nombre) y `clase_mayor_probabilidad` (y su nombre), además del modo, el umbral, la decisión, las probabilidades calibradas y crudas de cada clase, la baja confianza, la versión del modelo y la fecha.
- Página «Acerca del modelo» con las métricas de test e IC 95 %, los modos, las limitaciones y la cita de HAM10000.

Diseño: tokens de §5.2 en `web/src/styles/tokens.css` y tipografía del sistema. La sospecha se marca con color, icono y texto. Contraste WCAG AA verificado con axe ([`resultados/app_web_accesibilidad.md`](resultados/app_web_accesibilidad.md)).

## Pruebas

| Comando (en `web/`) | Qué prueba | Necesita |
|---|---|---|
| `npm test` | Vitest: `postprocess` (calibración, regla de decisión con casos límite, modos, baja confianza), `files`, `zip` (subcarpetas, `__MACOSX`, límites, `..`, cifrados, bombas ZIP), exportación y coherencia de `vercel.json` | — |
| `npm run test:parity` | Paridad JS ↔ Python (§4.2) en Chromium | fixtures locales |
| `npm run test:e2e` | E2E en Chromium y Firefox: una imagen, varias, carpeta, ZIP, ZIP con inválidos, modos, exportación, detalle, cancelación, «Nueva carga», CSP; y decisión frente a `fixtures.json` | build (lo hace el script); fixtures para la última |
| `npm run test:a11y` | axe-core en 6 estados (0 violaciones graves o críticas) y navegación con teclado | build (lo hace el script) |
| `npm run test:perf` | Tiempo por imagen (50 imágenes, Chromium y Firefox) y memoria con 300 imágenes (Chromium) | build (lo hace el script); HAM10000 crudo |
| `python -m pytest tests/test_export_web_model.py` (en `training/`) | Manifiesto coherente con el preregistro, SHA-256 y forma del ONNX | — |

Reportes: [`app_web_export.json`](resultados/app_web_export.json), [`app_web_paridad.md`](resultados/app_web_paridad.md), [`app_web_accesibilidad.md`](resultados/app_web_accesibilidad.md), [`app_web_rendimiento.md`](resultados/app_web_rendimiento.md).

## Despliegue en Vercel (lo hace el usuario)

1. Push de la rama `app-web` a GitHub.
2. En Vercel: «Add New Project» → importar `Jgalvis01/tesis` → **Root Directory: `web`** → Framework: Vite → Build `npm run build` → Output `dist` (ya declarados en `web/vercel.json`).
3. Rama de producción: `app-web` (Settings → Git), o desplegar como Preview.
4. En la URL publicada, comprobar: `crossOriginIsolated` es `true` en la consola, el modelo carga («Modelo listo»), se procesa una imagen de prueba y un ZIP de prueba.
5. Comprobar las CSP con `curl`, sustituyendo `<URL>` y el `<hash>` del worker (visible en la pestaña Red del navegador o en `web/dist/assets/` tras `npm run build`):

   ```bash
   curl -sI <URL>/ | grep -i content-security-policy
   # → script-src 'self' 'wasm-unsafe-eval'   (sin 'unsafe-eval')
   curl -sI <URL>/assets/inference.worker-<hash>.js | grep -i content-security-policy
   # → script-src 'self' 'wasm-unsafe-eval' 'unsafe-eval'
   ```

   Si la respuesta del worker no lleva `'unsafe-eval'`, el modelo no cargará: revisar que la regla del worker siga después de la global en `vercel.json`.

## Limitaciones

- **Solo imágenes dermatoscópicas.** Con fotos de celular sin dermatoscopio los resultados no son fiables.
- **Sin validación clínica**: es un prototipo de investigación. Se suman las limitaciones del modelo (Fase E2, `fase_e2_test.md` §9): solo HAM10000, una partición, clases con pocos casos en test, caída val → test y segundo uso del test.
- **El rendimiento depende del equipo y del navegador** (ver el reporte de rendimiento).
- **Imágenes con transparencia:** el lienzo del navegador premultiplica el alfa, así que el RGB de los píxeles semitransparentes puede diferir del de `cv2.imread`. Las imágenes dermatoscópicas JPEG no tienen alfa.
- **CSP del worker con `'unsafe-eval'`** (ver §Seguridad).

## Historial de cambios

- **2026-11-08 (cierre):** La columna de resultados pasa a ser «Clasificación» según la regla del modo, coherente con las métricas de la tesis; la clase con mayor probabilidad pasa al detalle. CSV y JSON con `clasificacion_regla` y `clase_mayor_probabilidad`.
- **2026-11-08:** Creación del documento (Adenda v8.0, Fases 0–6): especificación del preprocesamiento, exportación a ONNX con criterio sustituto del paso 1 (PARADA 1), paridad JS ↔ Python idéntica bit a bit (PARADA 3), CSP del worker (opción A), interfaz, pruebas y despliegue.
