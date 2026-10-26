# Documentación: Pipeline de Pre-procesamiento de Imágenes

## 1. Introducción
El pre-procesamiento es una etapa crítica en el análisis automatizado de imágenes dermatoscópicas. Las imágenes crudas obtenidas clínicamente (dataset HAM10000) presentan una gran variabilidad debido a diferentes dispositivos de captura, iluminación, presencia de vello y ruido intrínseco del sensor. El objetivo de este módulo (`preprocessing/`) es estandarizar las imágenes antes de ser introducidas en los modelos de aprendizaje profundo.

## 2. Redimensionamiento y Encuadre (Resize & Aspect Ratio)
### 2.1 Justificación Técnica y Clínica
Las redes neuronales requieren dimensiones de entrada uniformes (`224×224×3`).
- **Estrategia (`pad`):** Dado que las imágenes dermatoscópicas pueden tener diferentes relaciones de aspecto, forzar un redimensionamiento directo distorsionaría geométricamente la lesión, alterando la simetría. Por tanto, se emplea relleno simétrico (*padding*) antes de escalar a `224×224`.

## 3. Eliminación de Artefactos (Hair Removal & Denoising)
### 3.1 Denoise y Filtro Mediano
- **Implementación:** Se aplica un filtro mediano (`median_kernel_size: 3`) para reducir el ruido *salt-and-pepper* y suavizar texturas espurias conservando los bordes de la lesión.
### 3.2 Eliminación de Vello (DullRazor / Operadores Morfológicos)
- **Implementación:**
  1. Transformación morfológica *Black-Hat* para aislar el vello oscuro sobre la piel.
  2. Binarización mediante umbralización.
  3. Reconstrucción de las áreas ocluidas mediante *Inpainting* (Telea).

## 4. Mejora de Contraste (CLAHE)
- **Algoritmo:** *Contrast Limited Adaptive Histogram Equalization* (CLAHE) sobre el canal L en el espacio de color LAB (`clahe_clip_limit: 2.0`).
- **Beneficio:** Opera localmente evitando saturar zonas brillantes y limita la amplificación del ruido.

## 5. Normalización Delegada al Consumidor
La normalización de intensidad por canal no se ejecuta en disco (`active: false` en `pipeline_config.yaml`). Las imágenes se guardan como PNG `uint8` en `[0, 255]` dentro de `preprocessing/data/processed/ham10000/`, y cada arquitectura aplica su `preprocess_fn` específica on-the-fly dentro de `DatasetLoader` (`training/src/data/dataset_loader.py`).

## Historial de cambios
- **2026-10-26:** Confirmado el contrato de salida `uint8 [0, 255]` hacia los 5 modelos de la suite `main_v1` y la exclusión de cualquier directorio fuera de `processed/` en `DatasetLoader`.
