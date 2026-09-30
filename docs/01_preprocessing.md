# Documentación: Pipeline de Pre-procesamiento de Imágenes

## 1. Introducción
El pre-procesamiento es una etapa crítica en el análisis automatizado de imágenes dermatoscópicas. Las imágenes crudas obtenidas clínicamente (dataset HAM10000) presentan una gran variabilidad debido a diferentes dispositivos de captura, iluminación, presencia de vello, y ruido intrínseco del sensor. El objetivo de este módulo es estandarizar las imágenes antes de ser introducidas en los modelos de aprendizaje profundo.

## 2. Redimensionamiento y Encuadre (Resize & Aspect Ratio)
### 2.1 Justificación Técnica y Clínica
Las redes neuronales pre-entrenadas (como DenseNet-121 y ResNet-50) requieren dimensiones de entrada uniformes. La literatura estandariza un tamaño de entrada de `224x224` píxeles para aprovechar los pesos preentrenados en *ImageNet*. 
- **Estrategia (Padding):** Dado que las imágenes dermatoscópicas pueden tener diferentes relaciones de aspecto (aspect ratio), forzar un redimensionamiento directo distorsionaría geométricamente la lesión, alterando el cálculo de la simetría (un factor clave en el diagnóstico ABCDE de melanoma). Por tanto, empleamos una estrategia de *padding* (relleno), añadiendo bordes negros para mantener la relación de aspecto original antes de escalar a 224x224.

## 3. Eliminación de Artefactos (Hair Removal & Denoising)
### 3.1 Denoise y Filtro Mediano
- **Implementación:** Se aplica un filtro mediano (`median_kernel_size: 3`) para reducir el ruido *salt-and-pepper* y suavizar texturas no deseadas, conservando los bordes importantes de la lesión.
### 3.2 Eliminación de Vello (DullRazor / Operadores Morfológicos)
- **Concepto:** El vello actúa como una oclusión, ocultando estructuras de pigmentación de la lesión subyacente.
- **Implementación:** Se implementa una técnica morfológica inspirada en *DullRazor*:
  1. Transformación de sombrero negro (*Black-Hat*) o detección de crestas para aislar los pelos oscuros sobre piel clara.
  2. Binarización mediante umbralización (Thresholding).
  3. Reconstrucción de las áreas ocluidas mediante *Inpainting* usando algoritmos de difusión (ej. Telea o Navier-Stokes).

## 4. Mejora de Contraste (CLAHE)
### 4.1 Justificación
Algunas lesiones presentan bajo contraste entre la pigmentación y la piel circundante, lo que dificulta la extracción de características de textura (como el velo azul-blanco o la red de pigmento atípica).
### 4.2 Implementación
- **Algoritmo:** *Contrast Limited Adaptive Histogram Equalization* (CLAHE).
- **Parámetros:** `clahe_clip_limit: 2.0`. 
- **Beneficio:** A diferencia de la ecualización de histograma global que satura las zonas más brillantes, CLAHE opera de manera local (en pequeñas cuadrículas de la imagen) y limita la amplificación del contraste para no resaltar el ruido.

## 5. Normalización
La normalización de la intensidad de píxeles no se ejecuta en esta etapa estática (se encuentra como `active: false` en `pipeline_config.yaml`). En su lugar, el pipeline ha sido diseñado para delegar este paso al *DataLoader* de TensorFlow/Keras en tiempo real. 
- **Razón:** Cada arquitectura preentrenada (DenseNet, ResNet, MobileNet) fue entrenada en ImageNet con esquemas de normalización ligeramente distintos (e.g., escalado `[0,1]`, escalado `[-1,1]`, o estandarización mediante sustracción de medias de canales `[0.485, 0.456, 0.406]`). Al diferir la normalización al momento de inferencia/entrenamiento mediante sus rutinas específicas (`tf.keras.applications.*.preprocess_input`), se asegura la máxima compatibilidad y precisión del modelo base.
