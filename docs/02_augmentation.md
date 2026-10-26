# Documentación: Aumento de Datos (Data Augmentation)

## 1. Introducción y Justificación
El aumento de datos previene el sobreajuste (*overfitting*) en redes convolucionales e híbridas sobre datasets dermatoscópicos desbalanceados como HAM10000. El objetivo es generar variaciones geométricas y fotométricas clínicamente plausibles en cada época de entrenamiento sin alterar la semántica diagnóstica de la lesión.

## 2. Estrategia Oficial: Aumento Online en `tf.data`
El entrenamiento utiliza exclusivamente las imágenes originales preprocesadas de `preprocessing/data/processed/ham10000/`. El motor histórico de aumento offline con Albumentations fue retirado a [`../archive/legacy_offline_augmentation/`](../archive/legacy_offline_augmentation/).

Orden exacto del pipeline en `DatasetLoader` (`training/src/data/dataset_loader.py`):
```text
cache → shuffle (solo train) → batch → aumento (solo train) → float32 → preprocess_fn → sample_weight (solo train) → prefetch(2)
```

Las particiones de validación (`val`) y prueba (`test`) no reciben aumento de datos y son estrictamente determinísticas entre pasadas.

## 3. Transformaciones Aplicadas en Entrenamiento

| Transformación | Parámetro | Implementación | Justificación Clínica |
|---|---|---|---|
| Flip horizontal | `p = 0.5` | `tf.image.random_flip_left_right` | Invariancia a lateralidad |
| Flip vertical | `p = 0.5` | `tf.image.random_flip_up_down` | Invariancia a orientación vertical |
| Rotación continua | `±20°` (`fill_mode="reflect"`) | Transformación afín / Keras | Invariancia angular sin bordes negros artificiales |
| Zoom | `±10%` (`fill_mode="reflect"`) | Recorte/escala con reflexión | Simula variaciones de distancia del dermatoscopio |
| Brillo | `±0.15` (escala `[0, 255]`) | `tf.image.random_brightness` | Variación de intensidad LED del dermatoscopio |
| Contraste | `[0.85, 1.15]` (`±0.15`) | `tf.image.random_contrast` | Variación en prominencia de estructuras pigmentadas |
| Tono (*Hue*) | **Desactivado (`0`)** | No se aplica | El matiz (azul-gris, marrón, rojizo) es señal diagnóstica crítica |

## 4. Compensación del Desbalance de Clases
En lugar de sobremuestrear imágenes en disco o usar muestreo balanceado por lotes, el desbalance se compensa mediante pesos por muestra (`sample_weight`) en modo `sqrt_balanced`:
$$w_c = \sqrt{\frac{N}{C \cdot N_c}}$$
Sobre la partición `train` del split agrupado (`ham10000_grouped_seed42.csv`), los pesos resultantes son:
`nv: 0.46, mel: 1.13, bkl: 1.14, bcc: 1.67, akiec: 2.09, vasc: 3.17, df: 3.53`.

> **Nota sobre muestreo balanceado (`r6`):** Durante el diagnóstico de `E1_B`, la corrida `r6` probó muestreo balanceado (`sample_from_datasets`) sin pesos de clase y **colapsó** (`val accuracy=0.6765`, `val balanced_acc=0.3357`, `val Macro-F1=0.2873`), por lo que fue eliminada del código activo.

## Historial de cambios
- **2026-10-26:** Estandarizado el orden del pipeline `cache → shuffle → batch → aumento → float32 → preprocess_fn → sample_weight` con rotación continua `±20°` y zoom `±10%` (`fill_mode="reflect"`), archivando `preprocessing/src/augmentation/` en `archive/legacy_offline_augmentation/`. Documentado el colapso y retiro de `r6` (muestreo balanceado).
- **2026-10-22:** Confirmado en E1_B que el flujo oficial solo consume imágenes originales procesadas con aumento online en `train`.
