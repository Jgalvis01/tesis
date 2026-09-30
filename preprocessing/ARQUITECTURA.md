# Arquitectura de preprocesamiento — HAM10000

## 1. Objetivo

Gestionar una base de datos compuesta por imágenes cutáneas etiquetadas aplicando limpieza, preprocesamiento y aumento de datos para el entrenamiento de métodos de aprendizaje profundo.

## 2. Alcance

Este documento define la arquitectura del módulo de datos que alimenta el entrenamiento del CNN de detección de melanoma. Cubre: ingesta (imagen única o carpeta), curación del dataset HAM10000, preprocesamiento de imagen, aumento de datos y persistencia de salida. La arquitectura está diseñada para ser extensible a otras bases de datos de lesiones cutáneas (ISIC, PH2) mediante una capa de adaptadores, sin modificar el resto del pipeline. No cubre la arquitectura del modelo ni el ciclo de entrenamiento en sí — este pipeline entrega los datos ya listos para esas etapas.

## 3. Arquitectura general

Flujo de extremo a extremo:

```
Entrada (imagen única | carpeta)
        │
        ▼
Ingesta y validación            ── en memoria, pre-filtra corruptos
        │
        ▼
Curación de metadatos y partición  ── solo modo carpeta/dataset
        │
        ▼
Distribución a workers          ── cada worker recibe imagen + su partición
        │
        ▼
Motor de preprocesamiento       ── aplica a train/val/test y a inferencia
        │
        ▼
Salida Preprocesada             ── tensor en memoria | archivos (train, val, test) + manifest
        │
        ▼
Motor de aumento de datos       ── CLI independiente (run_augmentation.py), lee imágenes de train/
        │
        ▼
Salida Aumentada                ── archivos en carpeta augmented/ + augmentation_manifest.json
```

Todo el flujo está gobernado por una capa de configuración transversal y una capa de logging/manejo de errores que corre en paralelo a cada etapa.

### 3.1 Entrada

Interfaz única (`ImageSource`) con dos implementaciones:

- **Imagen única**: recibe una ruta, produce un elemento de trabajo.
- **Carpeta**: escanea el directorio, filtra por extensión válida, construye una cola de referencias (ruta + id).

Ambas exponen la misma salida hacia la siguiente capa, así el resto del pipeline no distingue el origen.

### 3.2 Ingesta y validación

Por cada referencia: verifica que el archivo abre, detecta corruptos, chequea dimensiones y espacio de color. Los inválidos se descartan y quedan registrados; el lote continúa sin detenerse.

### 3.3 Curación de metadatos (solo modo carpeta/dataset)

- Vinculación con `HAM10000_metadata.csv` (`lesion_id`, `dx`, tipo de lesión, fuente).
- Detección de duplicados.
- Registro de distribución por clase.
- Partición train/val/test estratificada, evitando fuga de datos por `lesion_id`/paciente.

Se salta por completo en modo imagen única (inferencia).

### 3.3.1 Adaptador de metadatos multi-dataset

El resto del pipeline no conoce HAM10000 directamente. La curación depende de un adaptador que traduce el formato propio de cada dataset a un esquema interno común:

- Esquema común: `image_id`, `label`, `group_id` (para evitar fuga de datos por paciente/lesión), `source`.
- Un adaptador por dataset (`HAM10000Adapter`, `ISICAdapter`, `PH2Adapter`) implementa la misma interfaz y traduce sus columnas particulares a ese esquema.
- `deduplication.py` y `split_generator.py` operan siempre contra el esquema común, nunca contra las columnas nativas de un dataset.
- La configuración incluye un campo `dataset` que indica al orquestador qué adaptador instanciar.

Agregar un dataset nuevo implica escribir un adaptador nuevo — el resto de la arquitectura (preprocesamiento, aumento, salida) no cambia.

### 3.4 Motor de preprocesamiento

Aplica a todas las particiones y también en inferencia. Orquestador config-driven, etapas independientes y activables/desactivables:

1. **Redimensionado** — ajuste a resolución fija (224×224). Estrategia de aspect ratio (resize directo, padding o crop) como parámetro configurable.
2. **Reducción de ruido** — filtro de mediana 3×3 + eliminación de vello por morfología (top-hat + inpainting).
3. **Mejora de contraste** — CLAHE (clipLimit=2) sobre canal de luminancia (LAB), corrección de iluminación como sub-etapa condicional.
4. **Normalización** — reducida en alcance: garantiza únicamente un formato común de salida (`uint8`, rango `[0,255]`), sin aplicar una normalización específica de backbone. Motivo: ResNet-50 (formato Caffe, sin división por desviación estándar), DenseNet-121 (formato Torch, con media/std) y MobileNetV3 (espera píxeles crudos, reescalado incorporado en el propio modelo) esperan normalizaciones mutuamente excluyentes — fijar una sola en disco rompería a dos de las tres arquitecturas, o exigiría guardar tres copias del dataset. La normalización final se delega al consumidor: `dataset_loader.py` en entrenamiento (`arquitecturaEntrenamiento.md`), y al backend del aplicativo web en inferencia, usando el `preprocess_input` de la arquitectura finalmente seleccionada. Aplica igual en modo carpeta y en modo imagen única.
5. **Segmentación ROI** (opcional) — umbral Otsu o máscara de lesión.

### 3.5 Motor de aumento de datos (solo partición train)

Módulo independiente ejecutado mediante su propio script (`run_augmentation.py`) que procesa las imágenes de entrenamiento una vez guardadas en disco. Nunca se aplica en validación, test ni inferencia. Cuenta con su propio motor orquestador (`AugmentationEngine`) que combina las etapas usando Albumentations (con `border_mode=0` para relleno negro en transformaciones afines):

- **Geométricas (`A.Affine`, `A.Rotate`, `A.Flip`)** — rotación (±15°), flip horizontal/vertical, traslación (±10%), zoom (0.9–1.1), shear (±4.5°). Unificadas principalmente bajo transformaciones afines para mayor eficiencia computacional.
- **Fotométricas (`A.RandomBrightnessContrast`, `A.HueSaturationValue`)** — ajustes de brillo y contraste (±10%), y variación de saturación (±10%). El cambio de tono (hue) se mantiene en 0 de forma estricta para evitar la generación de colores irreales que confundan la detección de melanoma.
- **Balanceo de clases (`ClassBalancer`)** — sobremuestreo dirigido. El motor genera un plan de aumento (`compute_augmentation_plan`) evaluando los metadatos y calculando una cuota de variantes aumentada específica para cada imagen; garantizando que las clases minoritarias reciban más copias generadas y balanceando numéricamente el dataset resultante en disco.

### 3.6 Capa de configuración

Objeto de configuración central: resolución objetivo, etapas activas de preprocesamiento y aumento, parámetros de cada una. Misma arquitectura de motor, dos configuraciones distintas:

- **Entrenamiento** (carpeta): preprocesamiento + aumento activos, normalización detenida en `uint8`/[0,255] (ver 3.4), salida a disco + manifest.
- **Inferencia web** (imagen única): mismas etapas y parámetros de preprocesamiento que entrenamiento — incluida la salida en `uint8`/[0,255] — aumento desactivado, salida en memoria.

La consistencia entre ambas configuraciones es crítica: si el preprocesamiento de inferencia no reproduce exactamente el de entrenamiento, el modelo falla en producción sin error visible en el código. Esto incluye la normalización de backbone aplicada aguas abajo: el backend debe usar exactamente el mismo `preprocess_input` que se usó para entrenar la arquitectura finalmente seleccionada.

### 3.7 Capa de salida

- Imagen única: retorna el tensor procesado directamente.
- Carpeta: escribe las imágenes procesadas en data/processed/<dataset>/<partición>/, según la partición asignada en la curación, y genera un manifest (ruta original, ruta de salida, partición, etapas aplicadas, parámetros, advertencias). El manifest sustenta los ablation studies: permite reprocesar con una etapa desactivada y comparar sin reescribir código.

### 3.8 Logging y manejo de errores

Transversal a todo el pipeline: cada imagen que falla se registra con su causa sin detener el lote. Tracking de progreso para lotes grandes. El muestreo aleatorio de pares antes/después para inspección visual no forma parte del flujo automático: se ejecuta manualmente desde `notebooks/` sobre los resultados ya escritos, usando el manifest para localizar los pares.

### 3.9 Ejecución paralela (solo modo carpeta)

El `batch_loader` divide la cola de imágenes en chunks y los distribuye en un pool de procesos (`multiprocessing.Pool` o `joblib.Parallel`), uno por núcleo disponible. Cada worker ejecuta el pipeline completo (preprocesamiento y, si corresponde, aumento) sobre su chunk de forma independiente y devuelve su porción de manifest; los manifests parciales se consolidan al final — evita mantener las +10,000 imágenes de HAM10000 en memoria a la vez. Un worker que falla en una imagen registra el error en su porción de manifest y continúa, mismo comportamiento de tolerancia a fallos de 3.8, ahora en paralelo. `num_workers` y `chunk_size` son parámetros de configuración, no valores fijos en código, porque el recurso técnico del anteproyecto es un computador personal sin garantía de cómputo homogénea entre ejecuciones. El split se resuelve antes de instanciar el pool: cada elemento de trabajo entregado a un worker lleva su partición asignada, de modo que el worker decide localmente si aplica aumento (solo `train`) y en qué subcarpeta de `data/processed/<dataset>/` escribe. Esto evita reorganizar archivos después del procesamiento.

## 4. Pila tecnológica y justificación

| Componente | Tecnología | Por qué |
|---|---|---|
| Lenguaje base | Python 3.10+ | Compatibilidad directa con TensorFlow/Keras, ya definido en el stack de la tesis |
| Manipulación de imagen | OpenCV (cv2) | Implementa nativamente filtro de mediana, CLAHE, morfología para vello y umbral Otsu; backend en C++, rápido para lotes grandes |
| Operaciones numéricas | NumPy | Vectorización de escalado sobre arrays de imagen |
| Aumento de datos | Albumentations | Librería especializada en augmentation de visión; cubre todas las transformaciones reportadas en la literatura con control de probabilidad por transformación; más rápida que `ImageDataGenerator` de Keras y compatible directa con arrays de OpenCV/NumPy |
| Metadatos y particiones | Pandas + scikit-learn | Pandas maneja el CSV de metadatos de HAM10000; scikit-learn (`train_test_split` estratificado o `StratifiedGroupKFold`) particiona sin fuga de datos por lesión |
| Adaptación de datasets | Patrón Adapter (clases Python) | Aísla el formato propio de cada dataset del resto del pipeline; agregar un dataset nuevo no requiere tocar preprocesamiento ni aumento |
| Configuración del pipeline | YAML (PyYAML) | Formato declarativo y legible para activar/desactivar etapas sin tocar código, requisito para los ablation studies |
| Orquestación de etapas | Clases Python con interfaz común (patrón Strategy/Pipeline) | Cada etapa queda intercambiable y testeable de forma aislada |
| Procesamiento paralelo | multiprocessing / joblib | HAM10000 supera 10,000 imágenes; el procesamiento secuencial no escala |
| Persistencia de salida | PNG + manifest CSV/JSON | Formato simple, inspeccionable manualmente, compatible con cualquier framework aguas abajo |
| CLI de ejecución | argparse o Click | Distingue automáticamente si el argumento recibido es un archivo o un directorio |
| Logging | módulo `logging` de Python | Registro de errores por imagen sin detener el lote |
| Pruebas unitarias | pytest | Cada etapa es una función pura, testeable de forma aislada, alineado con el diseño modular |

## 5. Estructura de carpetas

```
preprocessing/
├── config/
│   └── pipeline_config.yaml        # Parámetros, etapas activas/inactivas y dataset a usar
├── data/
│   ├── raw/                        # Organizado por dataset: raw/ham10000/, raw/isic2019/, raw/ph2/ — solo lectura
│   ├── processed/                  # Salida base por dataset y partición: processed/<dataset>/{train,val,test}/
│   └── augmented/                  # Copias aumentadas de la partición train: augmented/<dataset>/train/
├── src/
│   ├── ingestion/
│   │   ├── single_image_loader.py  # Carga de una sola imagen
│   │   ├── batch_loader.py         # Escaneo, cola de carpeta y distribución en chunks a un pool de workers
│   │   └── validator.py            # Verificación de formato y corrupción
│   ├── curation/
│   │   ├── adapters/
│   │   │   ├── base_adapter.py     # Interfaz común: image_id, label, group_id, source
│   │   │   ├── ham10000_adapter.py
│   │   │   ├── isic_adapter.py
│   │   │   └── ph2_adapter.py
│   │   ├── metadata_linker.py      # Usa el adaptador correspondiente según config
│   │   ├── deduplication.py        # Detección de duplicados
│   │   └── split_generator.py      # Partición estratificada train/val/test
│   ├── preprocessing/
│   │   ├── resize.py
│   │   ├── denoise.py              # Filtro de mediana + eliminación de vello
│   │   ├── contrast.py             # CLAHE + corrección de iluminación
│   │   ├── normalize.py            # Garantiza formato común uint8/[0,255]; no aplica normalización de backbone
│   │   └── roi_segmentation.py     # Opcional
│   ├── augmentation/
│   │   ├── engine.py               # Motor central que orquesta el pipeline completo de augmentation
│   │   ├── geometric.py            # Rotación, flip, zoom, traslación, shear (A.Affine)
│   │   ├── photometric.py          # Brillo, contraste, saturación (A.HueSaturationValue)
│   │   └── class_balancer.py       # Planificador de variantes por imagen para balanceo de clases
│   ├── pipeline/
│   │   ├── orchestrator.py         # Motor que ejecuta las etapas según config
│   │   ├── stage_registry.py       # Registro de etapas disponibles
│   │   └── config_loader.py
│   ├── io/
│   │   ├── writers.py              # Escritura de imágenes procesadas
│   │   └── manifest.py             # Generación del manifest por imagen
│   └── utils/
│       ├── logging_utils.py
│       └── image_utils.py
├── logs/                            # Logs de ejecución por corrida
├── tests/                           # Pruebas unitarias, misma estructura que src/
├── notebooks/                       # QA visual antes/después, análisis exploratorio
└── scripts/
    ├── run_preprocessing.py         # CLI batch para preprocesamiento
    └── run_augmentation.py          # CLI batch independiente para aumento de datos
```

## 6. Consideraciones de diseño

- **Consistencia train/inferencia**: el motor de preprocesamiento es el mismo código en ambos contextos; solo cambia la configuración y la desactivación del aumento de datos en inferencia.
- **Ablation studies**: al ser cada etapa independiente y controlada por configuración, se puede reprocesar el dataset con una etapa desactivada sin tocar código, y comparar métricas.
- **Escalabilidad de carga**: la carpeta `data/raw/` nunca se modifica; la salida transformada vive exclusivamente en `processed/`, lo que permite reprocesar sin perder la fuente original. No hay etapa intermedia en disco: la validación ocurre en memoria durante el escaneo, antes de distribuir el trabajo a los workers.
- **Balanceo de clases**: el aumento agresivo de clases minoritarias vive en `augmentation/class_balancer.py`, separado de las transformaciones genéricas, para poder ajustar la estrategia de balanceo sin afectar el resto del aumento.
- **Manejo de errores por lote**: ninguna imagen corrupta detiene el procesamiento completo; el manifest documenta qué se descartó y por qué.
- **Extensibilidad a otros datasets**: la curación nunca referencia columnas de un dataset específico; cada fuente nueva solo requiere un adaptador que traduzca su metadata al esquema común (`image_id`, `label`, `group_id`, `source`), sin tocar preprocesamiento, aumento ni salida.
- **Separación de originales y aumentadas**: las imágenes aumentadas nunca se mezclan con processed/; viven en augmented/<dataset>/train/ y el manifest registra de qué imagen original proviene cada una. Esto permite entrenar con y sin aumento sin reprocesar, requisito del ablation study.
- **Orden de ejecución no negociable**: escanear → validar → vincular metadata → deduplicar → particionar → distribuir a workers. Cualquier reordenamiento que mueva la partición después del procesamiento obliga a reprocesar o reorganizar el dataset completo.
