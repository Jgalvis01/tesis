# Documentación: Arquitectura del Modelo y Entrenamiento

## 1. Arquitecturas Base (Backbones)
El sistema está diseñado para evaluar múltiples arquitecturas mediante un patrón de fábrica (Factory Pattern), pero centralmente basado en los *Backbones* más exitosos en la literatura médica:

### 1.1 DenseNet-121
- **Fundamento:** A diferencia de las redes convolucionales tradicionales donde cada capa se conecta solo a la siguiente, DenseNet conecta cada capa con todas las subsiguientes (conexiones densas).
- **Ventaja en Dermatoscopia:** Reutiliza masivamente las características (*Feature Reuse*). Los patrones de bajo nivel (como un borde) se combinan directamente con patrones de alto nivel (como asimetría general). Además, mitiga enormemente el problema del gradiente desvaneciente.
- **Implementación:** Se cargan los pesos preentrenados de *ImageNet*. Se remueve la cabeza clasificadora original (`include_top=False`).

### 1.2 Modificación de la Cabeza Clasificadora (Classification Head)
A la salida del extractor de características preentrenado (Backbone), se añade:
1. `GlobalAveragePooling2D()`: Reduce la dimensionalidad espacial sin añadir parámetros (previniendo sobreajuste).
2. `Dropout(0.3)`: Primera capa de regularización tras el pooling.
3. `Dense(256, activation='relu')`: Capa oculta para aprender representaciones complejas específicas de los datos dermatoscópicos. **256 neuronas** (actualizado de 128 en v2): DenseNet121 produce 1024 features tras el GAP; comprimir a 256 (4×) en lugar de 128 (8×) preserva más capacidad de discriminación para las 7 clases.
4. `Dropout(0.2)`: Segunda capa de regularización.
5. `Dense(7, activation='softmax')`: La capa final de clasificación multiclase (las 7 lesiones de HAM10000).

## 2. Estrategia de Transfer Learning y Fine-Tuning
El aprendizaje se divide en dos fases (estrategia de descongelamiento progresivo):
- **Fase 1 (Warm-up / Feature Extraction):** Se "congelan" los pesos del backbone preentrenado. Solo se entrena la nueva cabeza clasificadora añadida. El *Learning Rate* es alto (`1e-3`) para permitir un aprendizaje inicial rápido.
- **Fase 2 (Fine-Tuning):** Se "descongelan" las capas de los **últimos 2 bloques** del backbone (conv4 + conv5 en DenseNet/ResNet, expanded_conv_12–14 en MobileNetV3). **v2:** Se amplía desde solo el último bloque (~4% del backbone) hasta los últimos 2 bloques (~35%), permitiendo que el modelo adapte features de nivel medio a texturas dermatoscópicas. El *Learning Rate* es muy pequeño (`1e-5`) para no destruir el conocimiento preentrenado.

### 2.1 Estrategia de Flujo Local/Colab
El preprocesamiento y aumento de imágenes se ejecuta **localmente** en el PC de desarrollo (CPU, Albumentations). Los datos procesados y aumentados se comprimen y suben a Google Colab para el entrenamiento en GPU. Esto maximiza el uso de recursos de Colab (solo GPU, no procesamiento de imágenes).

## 3. Optimizador y Función de Pérdida
### 3.1 Optimizador (Adam)
Se utiliza `Adam` (Adaptive Moment Estimation) ya que calcula tasas de aprendizaje adaptativas para cada parámetro. Es el estándar en la literatura para esta tarea por su rápida convergencia.

### 3.2 Función de Pérdida
- **Categorical Cross-Entropy:** Mide la divergencia entre la distribución de probabilidad predicha por la red y la distribución real (one-hot vector).
- **Class Weights:** La pérdida general está matemáticamente ponderada (`class_weights: true`). Si la red se equivoca al clasificar una lesión muy rara (ej. Dermatofibroma), es penalizada con mucho más fuerza que si se equivoca en la clase mayoritaria (Nevo Melanocítico). Esto contrarresta el severo desbalance del dataset HAM10000.

## 4. Estrategia de Callbacks
Los *callbacks* son rutinas que se ejecutan al final de cada *Epoch* para tomar decisiones automatizadas:

### 4.1 Monitoreo de Métricas
A partir de **v3 (2026-10-21)**, los callbacks principales monitorean `val_macro_f1` (modo `max`) y también registran balanced accuracy y sensibilidad de MEL.

**Razón del cambio:** Accuracy puede quedar dominada por NV. Macro-F1 pondera las siete clases por igual y evita seleccionar checkpoints colapsados a la clase mayoritaria.

### 4.2 Early Stopping
- `monitor: "val_macro_f1"` (mode: `max`, patience: `20`, min_delta: `0.001`).
- El entrenamiento para si la accuracy de validación no mejora en al menos 0.1% durante 15 épocas consecutivas. Patience aumentado de 10 → 15 para dar margen suficiente al entrenamiento en Colab.

### 4.3 Model Checkpoint
- Guarda el modelo **únicamente si** la `val_macro_f1` de la época actual supera el máximo histórico.

### 4.4 ReduceLROnPlateau
- Si la `val_macro_f1` no mejora, reduce el learning rate según la configuración de la fase.

## 5. Augmentación Online (v2)
El pipeline usa augmentación **online** en el set de entrenamiento y no consume aumentos offline:

| Transformación | Parámetro | Justificación |
|---|---|---|
| Flip horizontal | p=0.5 | Invariancia a lateralidad |
| Flip vertical | p=0.5 | Variaciones de perspectiva |
| Rotación 90° | p~0.75 (0-3 veces) | Invariancia a orientación |
| Brillo | ±0.15 | Variaciones de iluminación |
| Contraste | ±0.15 | Bordes de distinta prominencia |
| Zoom (recorte+resize) | 80–100% | Simula distancia del dermatoscopio |

Usa transformaciones compatibles con `tf.data`; validación y test son deterministas.

## Historial de cambios
- 2026-10-22: Validada la ejecución de DenseNet121 con el flujo de dos fases,
  monitorización `val_macro_f1` y mixed precision en RTX A4000. E1_B alcanzó
  accuracy 0.5947, Macro-F1 0.5149 y sensibilidad MEL 0.8365. Esos valores
  son históricos y usaron postprocesado MEL no completamente registrado, no
  argmax puro. La adenda v1.3 ejecutó r1–r6 en validation y ninguna pasó el
  gate. Se corrigió la propagación de `mode: max` a
  `ReduceLROnPlateau`. La afirmación histórica de fine-tuning a `1e-5` no
  corresponde a la configuración vigente, que usa `1e-4`.
- 2026-10-21: Añadidas CNN-BiLSTM, fine-tuning de todo el backbone salvo BatchNorm y selección por Macro-F1.
