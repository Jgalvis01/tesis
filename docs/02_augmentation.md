# Documentación: Aumento de Datos (Data Augmentation)

## 1. Introducción y Justificación Teórica
El aumento de datos es esencial para prevenir el sobreajuste (*overfitting*) en las Redes Neuronales Convolucionales (CNNs), especialmente en el ámbito médico donde los datasets suelen ser limitados o presentar un alto desbalance de clases (como es el caso de HAM10000, dominado por nevos melanocíticos). El objetivo es generar variantes artificiales pero clínicamente plausibles de cada imagen, forzando al modelo a aprender características invariantes a la orientación, iluminación y escala.

Las configuraciones empleadas en este proyecto se derivan del análisis estadístico de los parámetros más exitosos reportados en la literatura (ej. el framework *GSARC*, *MedFusionNet*).

## 2. Transformaciones Geométricas
Las transformaciones geométricas simulan las diferentes formas en las que el dermatólogo o el dispositivo pueden capturar la lesión en el mundo real.

### 2.1 Rotación y Flips
- **Rotación Aleatoria (`[-15°, 15°]`):** Las lesiones en la piel no tienen una orientación fija; por lo tanto, el modelo debe ser invariante a la rotación. Un límite de 15° evita recortar esquinas excesivas de la imagen durante la rotación.
- **Flips Horizontales y Verticales (`p=0.5`):** Dada la simetría intrínseca de la piel, invertir horizontal o verticalmente la imagen con un 50% de probabilidad duplica efectivamente las variaciones de perspectiva sin alterar la semántica de la lesión.

### 2.2 Zoom y Traslación (A.Affine)
- **Zoom (`[0.8, 1.2]`):** Simula diferentes distancias focales o acercamientos del dermatoscopio a la piel. Es crítico para que el modelo aprenda a identificar estructuras sin depender del tamaño absoluto de la lesión en los píxeles.
- **Traslación (`10%`):** Desplaza ligeramente la lesión del centro matemático de la imagen. Muchos datasets médicos tienen un sesgo central (la lesión siempre está perfectamente centrada); la traslación rompe este sesgo.

## 3. Transformaciones Fotométricas
Las transformaciones fotométricas simulan las diferencias de hardware entre los dermatoscopios, diferentes configuraciones de luz polarizada/no polarizada, y el tono de piel del paciente.

### 3.1 Brillo y Contraste (`A.RandomBrightnessContrast`)
- **Parámetros:** Límite de `±0.2` (20% de variación) con probabilidad del 50%.
- **Justificación:** Variar el brillo simula la intensidad de la iluminación LED del dermatoscopio. Variar el contraste ayuda a que la red no dependa exclusivamente de bordes muy marcados.

### 3.2 Desenfoque Gaussiano (`A.GaussianBlur`)
- **Parámetros:** Sigma de `[0.1, 1.0]`, probabilidad del 30%.
- **Justificación:** Aproximadamente el 40% de la literatura recomienda este paso. Introduce un suavizado leve que previene que la red neuronal sobreajuste (*overfit*) sobre el ruido intrínseco del sensor de la cámara o microtexturas irrelevantes, forzándola a concentrarse en patrones macroscópicos.

### 3.3 Saturación (Color Jitter)
- **Parámetros:** Desplazamiento de saturación (`sat_shift_limit: 15`).
- **Control de Hue (`hue_shift_limit: 0`):** En la dermatoscopia, el matiz del color (*Hue*) está directamente ligado a la patología (ej. pigmento azul/gris, redes marrones oscuras). Alterar el *hue* aleatoriamente puede cambiar semánticamente una lesión (ej. volver artificialmente azulada una lesión inofensiva). Por ello, el *hue* se mantiene intacto, limitando las alteraciones únicamente a la *saturación* del color real.

## 4. Estrategia de Balance de Clases
La aumentación fotométrica y geométrica se combina con una estrategia de `oversample` (sobremuestreo) descrita en la configuración `pipeline_config.yaml`. Esto significa que el generador de datos aplica estas transformaciones aleatorias más veces a las imágenes de las clases minoritarias (ej. Dermatofibroma `df`), logrando así un equilibrio estadístico en la distribución que "ve" el modelo durante el entrenamiento.

## 5. Augmentación Online (v2, 2026-09-24) — Complemento durante Entrenamiento

### 5.1 Estrategia Dual: Offline + Online
El proyecto usa una **estrategia dual de augmentación** para maximizar la regularización:

| Tipo | Dónde ocurre | Herramienta | Cuándo |
|---|---|---|---|
| **Offline** (v1) | PC local (preprocessing) | Albumentations | Una vez, antes del entrenamiento |
| **Online** (v2) | Colab (durante entrenamiento) | `tf.image` nativo | En cada época, en tiempo real |

El flujo es:
1. **PC local:** `preprocessing/` genera 3 variantes aumentadas por imagen y las guarda en disco → se comprime y sube a Colab
2. **Colab (GPU):** En cada época, el pipeline `tf.data` aplica transformaciones aleatorias adicionales *on-the-fly* sobre cada imagen (original y aumentada offline)

Esto significa que el modelo **nunca ve exactamente la misma imagen dos veces**: la combinación de aumentos offline × online produce variabilidad prácticamente infinita.

### 5.2 Transformaciones Online
Se implementan en `dataset_loader._augment_online()` usando exclusivamente `tf.image` (sin Albumentations) para compatibilidad con el pipeline `tf.data` en GPU de Colab:

| Transformación | Parámetro | Justificación Clínica |
|---|---|---|
| Flip horizontal | p=0.5 | Lesiones sin orientación fija |
| Flip vertical | p=0.5 | Mayor variedad de perspectiva |
| Rotación 90° | 0–3 veces (p~0.75) | Invariancia a orientación cardinal |
| Brillo | ±0.15 | Variación de iluminación LED |
| Contraste | ±0.15 | Bordes de distinta prominencia |
| Zoom (recorte+resize) | 80–100% del tamaño | Distancia del dermatoscopio |

**Limitaciones intencionales:** No se modifica el *hue* (el matiz está ligado a la patología) ni se aplican shears grandes que deformen la geometría de la lesión.
