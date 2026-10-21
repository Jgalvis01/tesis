# Guía de Replicación y Análisis Profundo: Modelo Híbrido CNN-BiLSTM para Clasificación de Melanoma y Lesiones Cutáneas

**Referencia del Artículo:**  
Rajeshkumar, S., & Chowdhary, C. L. (2026). *Improved CNN with BiLSTM model for early melanoma and skin lesion classification*. Frontiers in Artificial Intelligence, 9:1808770. DOI: `10.3389/frai.2026.1808770`

---

## 1. Conjunto de Datos y Partición (Dataset & Split)

Para replicar los resultados del estudio sin incurrir en fuga de datos (*data leakage*), los autores establecieron las siguientes reglas sobre el dataset **HAM10000**:

* **Tamaño total:** $10,015$ imágenes dermatoscópicas distribuidas en $C = 7$ clases diagnósticas:
  1. **NV:** Nevos melanocíticos (*Melanocytic nevi*)
  2. **MEL:** Melanoma (*Melanoma*)
  3. **BKL:** Lesiones benignas similares a queratosis (*Benign keratosis-like lesions*)
  4. **BCC:** Carcinoma basocelular (*Basal cell carcinoma*)
  5. **AK:** Queratosis actínica (*Actinic keratoses*)
  6. **VASC:** Lesiones vasculares (*Vascular lesions*)
  7. **DF:** Dermatofibroma (*Dermatofibroma*)
* **División del Dataset (Estratificada y por Paciente):**
  * **Entrenamiento (70%):** $7,010$ imágenes.
  * **Validación (15%):** $1,502$ imágenes.
  * **Prueba / Test (15%):** $1,503$ imágenes.
* **Regla crítica contra *Data Leakage*:** 
  1. Todas las imágenes pertenecientes a un **mismo paciente** (`lesion_id` / `patient_id` en los metadatos de HAM10000) fueron asignadas al mismo subconjunto (entrenamiento, validación o prueba) para evitar que el modelo memorice características específicas del paciente.
  2. La normalización estadística y el aumento de datos (*data augmentation*) se aplicaron **estrictamente después** de dividir el conjunto de datos, calculando los parámetros solo sobre el conjunto de entrenamiento.

---

## 2. Pipeline de Preprocesamiento Paso a Paso

El flujo de preprocesamiento diseñado por los autores consta de cinco etapas secuenciales antes de alimentar la red neuronal:

### 2.1. Eliminación de Ruido y Artefactos
Las imágenes dermatoscópicas contienen vello, marcas de reglas milimetradas y burbujas de aire/gel.
* **Método:** Aplicación de **filtrado de mediana** (*median filtering*) combinado con **operaciones morfológicas** (como cierre morfológico / *inpainting* sobre máscaras de vello) para suavizar los artefactos preservando los bordes estructurales de la lesión.

### 2.2. Mejora de Contraste
Para resaltar cambios sutiles de pigmentación, bordes y texturas internas:
* **Método:** Ecualización de histograma (*Histogram Equalization*) o mejora de contraste adaptativa (como **CLAHE** - *Contrast Limited Adaptive Histogram Equalization*).

### 2.3. Segmentación de la Lesión
Necesaria para aislar la región de interés (ROI) y calcular las características clínicas basadas en la regla ABCDE:
* **Método:** Localización de la lesión mediante **umbralización adaptativa** (*adaptive thresholding*).

### 2.4. Redimensionamiento y Normalización (Z-Score)
* **Resolución fija:** Todas las imágenes se redimensionan a $H \times W \times C = 224 \times 224 \times 3$ píxeles.
* **Normalización de intensidad:** Estandarización a media cero ($\mu = 0$) y varianza unitaria ($\sigma = 1$) mediante la Ecuación (1) del artículo:
  $$I_{\text{norm}}(x,y) = \frac{I(x,y) - \mu}{\sigma}$$
  Donde $I(x,y)$ es la intensidad original del píxel, $\mu$ es la media y $\sigma$ es la desviación estándar de los valores de los píxeles.

### 2.5. Manejo del Desbalance de Clases y Aumento de Datos (*Data Augmentation*)
Dado el severo desbalance del dataset HAM10000 (donde la clase *NV* representa cerca del $67\%$ de los datos), aplicaron una estrategia doble **únicamentente durante el entrenamiento**:
1. **Transformaciones geométricas en línea (*Data Augmentation*):**
   * **Rotación aleatoria:** $\pm 20^\circ$
   * **Volteo (*Flipping*):** Horizontal y vertical.
   * **Escalado (*Scaling / Zoom*):** Factor entre $0.9$ y $1.1$.
2. **Pesos de clase (*Class Weighting*):**
   * En la función de pérdida, se asignaron pesos inversamente proporcionales a la frecuencia de aparición de cada clase en el dataset:
     $$w_c = \frac{N_{\text{total}}}{C \cdot N_c}$$
     Esto penaliza fuertemente los errores en clases minoritarias (como *DF*, *VASC*, *AK* y *MEL*).

---

## 3. Extracción de Características y Arquitectura del Modelo

El modelo propuesto combina características clínicas explícitas (regla ABCDE) con características espaciales profundas (CNN) y modelado secuencial bidireccional (BiLSTM), manteniendo un peso ligero de **$3.8\text{ millones}$ de parámetros**.

### 3.1. Extracción de Características Clínicas (Regla ABCDE)
A partir de las máscaras segmentadas de la lesión, se extraen y normalizan cinco descriptores clínicos:
* **A (Asymmetry):** Asimetría bilateral comparando las dos mitades de la lesión (sobre sus ejes principales).
* **B (Border irregularity):** Irregularidad del borde y complejidad del contorno (p. ej., índice de compacidad o dimensión fractal del perímetro).
* **C (Color variation):** Presencia y distribución estadística de múltiples colores dentro de la lesión.
* **D (Diameter):** Tamaño/área equivalente de la lesión (clínicamente sospechoso si es $> 6\text{ mm}$).
* **E (Evolution):** Cambios estructurales o de color. *(Ver Sección 6 de Análisis Crítico sobre este punto).*

Estos valores normalizados se concatenan con los vectores de características (*embeddings*) extraídos por la CNN antes de ingresar a la capa BiLSTM.

### 3.2. Módulo CNN (Extracción Espacial Jerárquica)
La red convolucional consta de **5 bloques convolucionales** secuenciales. Cada bloque aplica la operación:
$$F_k = \sigma(W_k * X + b_k)$$
* **Configuración por bloque:**
  * Capa `Conv2D` con kernel de $3 \times 3$ (con *padding* `'same'` según las dimensiones reportadas en la Figura 4).
  * Función de activación **ReLU** ($\sigma$).
  * Normalización por lotes (**Batch Normalization**).
  * Capa `MaxPooling2D` de tamaño $2 \times 2$ con paso (*stride*) de $2$.

* **Progresión exacta de dimensiones (según Figura 4):**
  1. **Entrada:** $224 \times 224 \times 3$
  2. **Bloque 1 ($32$ filtros):** `Conv2D` ($224 \times 224 \times 32$) $\rightarrow$ `MaxPool` ($112 \times 112 \times 32$)
  3. **Bloque 2 ($64$ filtros):** `Conv2D` ($112 \times 112 \times 64$) $\rightarrow$ `MaxPool` ($56 \times 56 \times 64$)
  4. **Bloque 3 ($128$ filtros):** `Conv2D` ($56 \times 56 \times 128$) $\rightarrow$ `MaxPool` ($28 \times 28 \times 128$)
  5. **Bloque 4 ($256$ filtros):** `Conv2D` ($28 \times 28 \times 256$) $\rightarrow$ `MaxPool` ($14 \times 14 \times 256$)
  6. **Bloque 5 ($256$ filtros):** `Conv2D` ($14 \times 14 \times 256$) $\rightarrow$ `MaxPool` ($7 \times 7 \times 256$)

### 3.3. Formación de Secuencias Espaciales
El mapa de características final del Bloque 5 tiene dimensiones de $7 \times 7 \times 256$ (que al aplanarse equivale a un vector de $12,544$ elementos). Para procesarlo secuencialmente:
* La cuadrícula espacial de $7 \times 7$ se reorganiza (*reshape*) en una secuencia ordenada de longitud $T = 49$:
  $$X = \{x_1, x_2, \dots, x_{49}\}$$
  Donde cada paso de tiempo $x_t \in \mathbb{R}^{256}$ representa una región espacial específica de la lesión (integrada con las características ABCDE).

### 3.4. Módulo BiLSTM (Modelado Contextual Bidireccional)
Para capturar dependencias espaciales de largo alcance (como asimetrías globales o transiciones de color de un extremo a otro de la lesión):
* **Arquitectura:** Una capa **Bidirectional LSTM** compuesta por dos redes LSTM (una hacia adelante $\text{LSTM}_f$ y otra hacia atrás $\text{LSTM}_b$), cada una con **$128$ unidades ocultas** (*hidden units*).
  $$\overrightarrow{h_t} = \text{LSTM}_f(x_t, \overrightarrow{h_{t-1}})$$
  $$\overleftarrow{h_t} = \text{LSTM}_b(x_t, \overleftarrow{h_{t+1}})$$
  $$h_t = [\overrightarrow{h_t}; \overleftarrow{h_t}] \in \mathbb{R}^{256}$$
* **Regularización:** Capa `Dropout` con probabilidad $p = 0.3$ después de la capa recurrente.

### 3.5. Cabezal de Clasificación
* **Capa Densa (Fully Connected):** $128$ neuronas (con activación ReLU).
* **Capa de Salida:** Clasificador `Softmax` con $C = 7$ neuronas:
  $$P(y = j \mid x) = \frac{e^{z_j}}{\sum_{k=1}^{C} e^{z_k}}$$

---

## 4. Configuración de Entrenamiento e Hiperparámetros

Para reproducir exactamente el entrenamiento del artículo, utiliza los siguientes parámetros (Tabla 2 y Secciones 3.8–3.9):

| Parámetro / Componente | Valor / Especificación |
| :--- | :--- |
| **Lenguaje y Framework** | Python 3.8, TensorFlow 2.10, Keras API |
| **Hardware Utilizado** | GPU NVIDIA Tesla V100 ($32\text{ GB}$ VRAM), CPU Intel Core i9-12900 / Xeon, $64\text{ GB}$ RAM |
| **Resolución de Entrada** | $224 \times 224 \times 3$ |
| **Tamaño de Lote (Batch Size)** | $32$ |
| **Optimizador** | Adam |
| **Tasa de Aprendizaje Inicial (LR)** | $0.001$ |
| **Función de Pérdida** | *Categorical Cross-Entropy* (ponderada por clase): $\mathcal{L} = -\sum_{i=1}^{N} y_i \log(\hat{y}_i)$ |
| **Épocas Máximas** | $100$ (convergió en la época $85$) |
| **Early Stopping** | Monitoreando `val_loss`, paciencia de $15$ épocas (en Sección 3.9 menciona $10$) |
| **Dropout** | $p = 0.3$ |
| **Tiempo Total de Entrenamiento** | $\approx 6.2\text{ horas}$ |
| **Tiempo de Inferencia** | $80\text{ ms}$ por imagen |

---

## 5. Métricas Obtenidas y Resultados Experimentales

### 5.1. Evolución del Entrenamiento (Convergencia)
* El modelo activó el *Early Stopping* en la **época 85**.
* **Pérdida de entrenamiento final (`train_loss`):** $0.05$
* **Pérdida de validación final (`val_loss`):** $0.08$

### 5.2. Estudio de Ablación y Rendimiento Global (Tabla 3)
Los autores compararon tres variantes arquitectónicas sobre el dataset HAM10000 para demostrar el aporte del BiLSTM:

| Modelo | Exactitud / Accuracy (%) | Precisión (%) | Sensibilidad / Recall (%) | F1-Score (%) |
| :--- | :---: | :---: | :---: | :---: |
| **CNN-only (Solo CNN)** | $96.5\%$ | $95.8\%$ | $95.2\%$ | $95.5\%$ |
| **CNN + LSTM (Unidireccional)** | $97.8\%$ | $97.1\%$ | $96.8\%$ | $96.9\%$ |
| **CNN + BiLSTM (Propuesto)** | **$98.7\%$** | **$97.9\%$** | **$97.5\%$** | **$97.7\%$** |

*(Nota: En el Resumen/Abstract del artículo se reporta un conjunto diferente de métricas globales: **Accuracy: $94.82\%$**, **Precision: $93.76\%$**, **Recall: $92.94\%$**, **F1-score: $93.35\%$**. En la Sección 6 explicamos por qué ocurre esta discrepancia).*

### 5.3. Rendimiento Desglosado por Clase (Tabla 4 y Figuras 7–9)
El análisis por clase muestra cómo se comporta el modelo frente al desbalance de datos, incluyendo los valores del Área Bajo la Curva ROC (**AUC-ROC**):

| Clase Diagnóstica | Precisión (%) | Recall / Sensibilidad (%) | F1-Score (%) | AUC-ROC |
| :--- | :---: | :---: | :---: | :---: |
| **MEL** (Melanoma) | $97.2\%$ | $95.5\%$ | $96.3\%$ | $0.982$ |
| **NV** (Nevos melanocíticos) | $98.9\%$ | $99.2\%$ | $99.0\%$ | $0.995$ |
| **BCC** (Carcinoma basocelular) | $96.5\%$ | $94.4\%$ | $95.4\%$ | $0.978$ |
| **BKL** (Queratosis benigna) | $97.3\%$ | $96.9\%$ | $97.1\%$ | $0.985$ |
| **AK** (Queratosis actínica) | $95.8\%$ | $93.3\%$ | $94.5\%$ | $0.971$ |
| **VASC** (Lesiones vasculares) | $94.1\%$ | $88.0\%$ | $90.9\%$ | $0.968$ |
| **DF** (Dermatofibroma) | $91.7\%$ | $88.2\%$ | $89.9\%$ | $0.963$ |
| **Promedio Macro (Calculado)** | **$95.93\%$** | **$93.64\%$** | **$94.73\%$** | **$0.977$** |

* **Análisis de la Matriz de Confusión (Figura 7):**
  * La clase **MEL** logra un $95.5\%$ de verdaderos positivos; su principal confusión ocurre con **NV** ($3.3\%$ de los melanomas fueron clasificados como nevos), además de un $0.4\%$ en BCC, $0.4\%$ en BKL y $0.4\%$ en AK.
  * Las clases minoritarias (**VASC** y **DF**) presentan la menor sensibilidad ($88.0\%$ y $88.2\%$), confundiéndose ocasionalmente con NV y BKL (alrededor de $4.0\%$ a $5.9\%$).

### 5.4. Comparación con el Estado del Arte (Tabla 5)
El aspecto más competitivo del trabajo es la relación entre **rendimiento y costo computacional**:
* Mientras que arquitecturas basadas en *Vision Transformers* ($86.4\text{M}$ parámetros, $96.8\%$ accuracy), *VGG-19* ($143.7\text{M}$ parámetros, $93.4\%$ accuracy) o *ResNet + BiLSTM* ($32.4\text{M}$ parámetros, $97.6\%$ accuracy) requieren gran capacidad de cómputo, el modelo propuesto alcanza **$98.7\%$ de exactitud** y **$95.5\%$ de recall en melanoma** con tan solo **$3.8\text{M}$ de parámetros**.

---

## 6. Análisis Crítico y Observaciones Técnicas para tu Replicación

Si vas a programar este pipeline desde cero o utilizar este artículo como referencia principal para tu tesis/investigación, debes tener muy presentes las siguientes **inconsistencias metodológicas y vacíos técnicos** detectados en el documento:

1. **Contradicción entre las métricas del Abstract y las Tablas de Resultados:**
   * En el *Abstract* afirman haber logrado **Accuracy = $94.82\%$**, **Precision = $93.76\%$**, **Recall = $92.94\%$** y **F1 = $93.35\%$**.
   * Sin embargo, en la Tabla 3, Tabla 5 y Figura 6 reportan **Accuracy = $98.7\%$**, **Precision = $97.9\%$**, **Recall = $97.5\%$** y **F1 = $97.7\%$**.
   * **Explicación técnica:** Si calculas el promedio macro (*macro-average*) directo de la Tabla 4 (como hicimos en la sección anterior), el Recall da $93.64\%$ y el F1 da $94.73\%$, valores muy cercanos a los del Abstract. Es muy probable que los valores del Abstract correspondan al evaluación en el conjunto de prueba (*Test set*) o métricas *Macro*, mientras que el $98.7\%$ (que en la Figura 6 aparece explícitamente etiquetado como *"Final Validation Accuracy: 98.7%"*) corresponda al promedio ponderado (*Weighted average*) o al mejor resultado sobre el conjunto de validación.

2. **Imposibilidad clínica de calcular la "E" (Evolución) en HAM10000:**
   * En la Sección 3.4 afirman extraer las 5 características de la regla **ABCDE**, definiendo *Evolution (E)* como el seguimiento de cambios de estructura o color a lo largo del tiempo.
   * No obstante, HAM10000 es un dataset de imágenes estáticas (un solo instante de tiempo para la inmensa mayoría de lesiones) y, de hecho, en la **Conclusión (Sección 5)** los propios autores admiten: *"The existing implementation also lacks the use of patient metadata or longitudinal lesion tracking"*. En cambio, en la Figura 2 cambiaron la palabra "Evolution" por **"Edge"** (Borde).
   * **Recomendación para tu código:** Extrae únicamente descriptores matemáticos de **ABCD** (Asimetría por superposición de mitades rotadas, Borde mediante índice de compacidad $P^2 / (4\pi A)$ o bordes de Canny, Color mediante media y desviación estándar en espacios RGB/HSV/LAB, y Diámetro mediante el área en píxeles de la máscara segmentada).

3. **Falta de especificación en la fusión CNN + ABCDE:**
   * El artículo menciona que el mapa final de la CNN ($7 \times 7 \times 256$) se aplana a $12,544$ y se reorganiza en una secuencia de longitud $T = 49$ (vectores de dimensión $256$) para el BiLSTM, y también dice que las características ABCDE se concatenan con los *embeddings* de la CNN antes de pasar al BiLSTM.
   * **Cómo implementarlo limpiamente en Keras/PyTorch:** 
     * Opción A: Concatenar el vector escalar de características ABCD (p. ej., $4$ a $10$ valores) a cada uno de los $49$ pasos espaciales, quedando una secuencia de forma `(batch_size, 49, 256 + N_abcd)` antes de entrar al `Bidirectional(LSTM(128))`.
     * Opción B: Pasar la secuencia `(batch_size, 49, 256)` por el `Bidirectional(LSTM(128))` y concatenar el vector ABCD con la salida de $256$ dimensiones del BiLSTM justo antes de la capa `Dense(128)`.

4. **Verificación del conteo de parámetros ($3.8\text{M}$):**
   * Los5 bloques convolucionales ($3 \times 3$) con filtros $[32, 64, 128, 256, 256]$ suman aproximadamente **$0.98\text{M}$ de parámetros**.
   * La capa `Bidirectional(LSTM(128))` recibiendo vectores de dimensión $256$ suma aproximadamente **$0.39\text{M}$ de parámetros**.
   * Si la capa BiLSTM tiene `return_sequences=True`, su salida es de $49 \times 256 = 12,544$; al conectarse con la capa `Dense(128)`, esa capa densa añade $12,544 \times 128 \approx \mathbf{1.61\text{M}}$ **de parámetros** (totalizando $\approx 3.0\text{M}$ a $3.8\text{M}$ si se usan dos capas convolucionales en el último bloque). Esto confirma que en su código usaron `return_sequences=True` en el BiLSTM seguido de un `Flatten()` antes de la capa `Dense(128)`.