# Paridad JS ↔ Python de la app web (Adenda v8.0 §4.2)

Generado: 2026-11-08T20:48:50.490Z · Resultado global: **CUMPLE**

## Entorno

| | Python (referencia) | Navegador |
|---|---|---|
| OpenCV | 5.0.0 (opencv-python) | 5.0.0 (OpenCV.js, @techstark/opencv-js) |
| onnxruntime | 1.31.1 (CPU) | 1.31.1 (onnxruntime-web, WASM, 4 hilo(s), crossOriginIsolated=true) |
| Decodificador JPEG | cv2.imread (libjpeg-turbo) | chromium 158.0.8127.18 (createImageBitmap) |
| Modelo | mobilenetv3_seed44_384.onnx · SHA-256 f2895c518cc9c633… | mismo archivo |

Fixtures: 120 imágenes crudas de **train** (semilla 42, ≥ 10 por clase): akiec 12, bcc 13, bkl 15, df 11, mel 15, nv 43, vasc 11.

## Preprocesamiento por etapa

Acumulado: pipeline JS completo desde el JPEG frente a la salida de Python de esa etapa. Criterio sobre todos los píxeles de los 120 fixtures: MAE ≤ 1.0 y p99 ≤ 10 (uint8).

| Etapa | MAE | p99 | Máx. | Elementos idénticos | Imágenes que incumplen por separado | Peor imagen (MAE) | Criterio |
|---|---|---|---|---|---|---|---|
| Decodificación JPEG (diagnóstico) | 0.000 | 0 | 0 | 100.00% | 0/120 | ISIC_0024946 (0.000) | — |
| Redimensionado con padding | 0.000 | 0 | 0 | 100.00% | 0/120 | ISIC_0024946 (0.000) | ✅ |
| Filtro de mediana | 0.000 | 0 | 0 | 100.00% | 0/120 | ISIC_0024946 (0.000) | ✅ |
| Eliminación de vello | 0.000 | 0 | 0 | 100.00% | 0/120 | ISIC_0024946 (0.000) | ✅ |
| CLAHE | 0.000 | 0 | 0 | 100.00% | 0/120 | ISIC_0024946 (0.000) | ✅ |

Aislado (diagnóstico): cada etapa JS aplicada a la salida de Python de la etapa anterior; mide el error que introduce cada etapa por sí sola.

| Etapa | MAE | p99 | Máx. | Elementos idénticos |
|---|---|---|---|---|
| Redimensionado con padding | 0.000 | 0 | 0 | 100.00% |
| Filtro de mediana | 0.000 | 0 | 0 | 100.00% |
| Eliminación de vello | 0.000 | 0 | 0 | 100.00% |
| CLAHE | 0.000 | 0 | 0 | 100.00% |

Control negativo (la prueba detecta diferencias): CLAHE de JS frente a la salida de vello de Python, MAE 8.391, elementos idénticos 2.89% → detecta la diferencia ✅.

## Salida del modelo

| Criterio | Exigido | Obtenido | |
|---|---|---|---|
| \|Δp_cal[mel]\| ≤ 0.02 | ≥ 95% | 100.0% (máx. 6.61e-6) | ✅ |
| Clase final igual, equilibrado (t = 0.2) | ≥ 97% | 100.0% | ✅ |
| Decisión de melanoma igual, equilibrado (t = 0.2) | ≥ 97% | 100.0% | ✅ |
| Clase final igual, alta_sensibilidad (t = 0.11) | ≥ 97% | 100.0% | ✅ |
| Decisión de melanoma igual, alta_sensibilidad (t = 0.11) | ≥ 97% | 100.0% | ✅ |
| `argmax` calibrado igual (informativo) | — | 100.0% | |
| Solo modelo: onnxruntime-web con la entrada exacta de Python, \|Δp\| máx. (informativo) | — | 1.84e-5 | |

## Imágenes peor alineadas (por \|Δp_cal[mel]\|)

| Imagen | Clase real | p_cal[mel] JS | p_cal[mel] Python | Δ | MAE resize / mediana / vello / CLAHE | Decisión igual (alta sens. / equil.) |
|---|---|---|---|---|---|---|
| ISIC_0032723 | mel | 0.5978 | 0.5978 | 6.61e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0030443 | mel | 0.5320 | 0.5320 | 6.46e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0026950 | mel | 0.4695 | 0.4695 | 5.17e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0026573 | nv | 0.2974 | 0.2974 | 4.84e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0033324 | mel | 0.8564 | 0.8564 | 3.26e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0025302 | df | 0.1959 | 0.1959 | 2.58e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0029696 | nv | 0.3111 | 0.3111 | 2.32e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0024599 | nv | 0.1480 | 0.1480 | 2.18e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0024367 | mel | 0.7377 | 0.7377 | 2.17e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |
| ISIC_0032922 | mel | 0.8311 | 0.8311 | 1.68e-6 | 0.00 / 0.00 / 0.00 / 0.00 | sí / sí |

Tiempo medio por imagen en esta prueba (decodificación + preprocesamiento con copia de etapas + inferencia): 110 ms. No es la medición de rendimiento de §5.3.
