# Arquitectura del Pipeline de Preprocesamiento de Imágenes Médicas

Este documento detalla la arquitectura, el diseño y las tecnologías empleadas en el sistema de preprocesamiento de imágenes dermatológicas (orientado a datasets como HAM10000, PH2, entre otros). 

El sistema está diseñado bajo una **arquitectura modular orientada a tuberías (pipeline)**, lo que permite paralelizar masivamente las operaciones y acoplar o desacoplar etapas de procesamiento según la configuración sin necesidad de modificar el código fuente.

---

## 1. Tecnologías y Librerías Principales

El sistema utiliza herramientas estándar de alto rendimiento en el ecosistema de Python para ciencia de datos y visión por computadora:

* **Python 3.x**: Lenguaje base del proyecto.
* **OpenCV (`cv2`)**: Motor principal para todas las transformaciones de imágenes (redimensionamiento, filtrado de ruido, ecualización de histogramas, segmentación). Se eligió por su alto rendimiento optimizado en C/C++.
* **Joblib (`LokyBackend`)**: Framework de paralelización. Se encarga de distribuir la carga de miles de imágenes (ej. las 10,015 de HAM10000) a través de los múltiples núcleos físicos y lógicos del procesador (ej. 12 workers paralelos). 
* **PyYAML**: Manejo del archivo de configuración `pipeline_config.yaml`, lo que permite que el sistema sea completamente dinámico.
* **Pathlib**: Librería estándar moderna de Python para el manejo de rutas de archivos independientes del sistema operativo (Windows/Linux).

---

## 2. Estructura de Módulos (Arquitectura de Software)

El código fuente está dividido funcionalmente dentro del directorio `src/`. Cada carpeta agrupa un dominio de responsabilidad específico del preprocesamiento bajo el principio de **Responsabilidad Única (SRP)**.

### `src/ingestion/` (Capa de Carga de Datos)
Responsable de encontrar y cargar las imágenes en la memoria.
- **`batch_loader.py`**: Escanea recursivamente carpetas (`rglob`) buscando imágenes con extensiones permitidas (`.jpg`, `.png`, etc.) y crea un inventario antes de procesar.
- **`single_image_loader.py`**: Se encarga de cargar a memoria RAM una imagen individual verificando su integridad mediante OpenCV (`cv2.imread`).
- **`validator.py`**: Valida que la imagen no esté corrupta antes de pasar al procesamiento (evita caídas en medio de la ejecución).

### `src/pipeline/` (Motor del Pipeline)
Es el corazón del sistema, se encarga de orquestar qué se debe ejecutar y en qué orden.
- **`config_loader.py`**: Parsea el archivo `pipeline_config.yaml` y expone un diccionario de Python estandarizado.
- **`stage_registry.py`**: Actúa como un "diccionario de funciones". Registra dinámicamente qué transformaciones de OpenCV corresponden a nombres en el archivo YAML (ej: `"resize"` -> `ResizeStage`).
- **`orchestrator.py`**: Toma una imagen cruda, lee el registro y aplica secuencialmente (como una línea de ensamblaje) los algoritmos matemáticos configurados. 

### `src/preprocessing/` (Capa de Transformaciones Core)
Contiene los algoritmos matemáticos y filtros de visión artificial. Cada archivo representa una "etapa" independiente:
- **`resize.py`**: Escala la imagen mediante interpolaciones avanzadas (ej. `INTER_CUBIC` o `INTER_LANCZOS4`) para evitar pérdida de calidad.
- **`denoise.py`**: Aplica filtros para eliminar ruido. Probablemente implementa un desenfoque gaussiano o filtros no locales (Non-Local Means) preservando los bordes de la lesión.
- **`contrast.py`**: Mejora el contraste (comúnmente utilizando ecualización de histogramas adaptativa - CLAHE), vital para resaltar patrones dermatoscópicos.
- **`roi_segmentation.py`**: Recorte o enmascaramiento para focalizar únicamente en la lesión (Region of Interest) eliminando los bordes negros o esquinas.
- **`normalize.py`**: Estandariza los valores de los píxeles para que la Red Neuronal los ingiera correctamente. Soporta estrategias configurables (ej. `scale_0_1`), pero destaca su configuración para usar `imagenet_standardization` (restar la media y dividir por la desviación estándar de ImageNet). Este último ajuste es un requisito estricto y mandatorio para preservar el rendimiento de pesos preentrenados en backbones como ResNet-50 o MobileNetV3 cargados vía `tf.keras.applications`.

### `src/augmentation/` (Capa de Aumento de Datos)
Técnicas de balanceo para Machine Learning (se aplican después del preprocesamiento base).
- **`geometric.py`**: Rotaciones, espejados (flip) e inclinaciones de la imagen.
- **`photometric.py`**: Variaciones sintéticas de brillo, saturación y contraste.
- **`artifact_augment.py`**: Inserción de artefactos sintéticos (como vello sintético o recortes circulares) para que el modelo IA aprenda a ignorarlos.
- **`class_balancer.py`**: Sobremuestreo (oversampling) para clases minoritarias en base a metadatos.

### `src/io/` (Capa de Salida y Escritura)
- **`writers.py`**: Escribe de manera segura la matriz de píxeles resultante al disco en formato optimizado (`.png` es preferible al `.jpg` en procesamiento médico porque no tiene compresión con pérdida).
- **`manifest.py`**: Genera un reporte JSON en tiempo real registrando metadatos de qué, cómo y dónde se procesó cada imagen individual.

---

## 3. Flujo de Ejecución Detallado (Ciclo de Vida)

Cuando se ejecuta el comando principal:
`python scripts/run_preprocessing.py "data/raw/ham10000"`

El sistema sigue exactamente estos pasos:

1. **Inicialización (`run_preprocessing.py`)**: 
   - Se procesan los argumentos pasados por consola.
   - Arranca el `logger` para registrar los eventos en consola y en el archivo `logs/preprocessing.log`.
2. **Carga de Configuración**: 
   - `ConfigLoader` lee `pipeline_config.yaml`. Esto define el tamaño deseado (ej. 224x224), y el orden exacto de las operaciones (ej: primero `resize`, luego `denoise`, luego `contrast`).
3. **Exploración de Directorio (`BatchLoader`)**: 
   - El sistema rastrea de manera recursiva la ruta brindada, recolectando la lista de todos los archivos `.jpg` o `.png` y construyendo referencias con un ID (nombre de archivo sin extensión).
4. **Distribución de Carga en Paralelo (Joblib)**:
   - Aquí ocurre la magia de rendimiento: `run_preprocessing.py` instancia un motor `Parallel` (usando Loky).
   - El trabajo total (10,015 imágenes) se divide automáticamente en lotes o fragmentos (*batches*). El motor dinámico (como viste en consola, ajusta el *batch_size* según qué tan rápido vaya, ej: *Setting batch_size=8*).
   - Envía las tareas de manera simultánea a los múltiples núcleos de la CPU.
5. **Procesamiento de cada Imagen (`process_single`)**:
   - Cada *worker* (núcleo) levanta una imagen con `SingleImageLoader`.
   - `Orchestrator` la pasa por la tubería de filtros (resize -> denoise -> contrast) según lo dictado.
6. **Almacenamiento (Escritura)**:
   - La imagen transformada es exportada mediante `ImageWriter` a la carpeta `data/processed/ham10000`.
   - El hilo devuelve un diccionario resumiendo el estado final de esa imagen (éxito, ruta origen, ruta destino, errores si los hubo).
7. **Consolidación (`Manifest`)**:
   - Una vez finalizan todos los *workers*, el hilo principal junta los miles de diccionarios devueltos y genera un archivo consolidado `manifest.json`.
   - Muestra el resumen final de tiempo y cierra el proceso.

## 4. Ventajas de este Diseño
1. **Extensibilidad**: Si se necesita agregar un nuevo algoritmo médico (por ejemplo un filtro de pelo "DullRazor"), solo se debe crear `src/preprocessing/dullrazor.py`, agregarlo al `stage_registry.py` y activar su nombre en el archivo `.yaml`. Cero riesgo de romper las partes existentes.
2. **Rendimiento Excepcional**: Al desacoplar lectura y escritura (I/O bound) de las matemáticas de matrices (CPU bound) y usar Joblib multiproceso, el pipeline escala automáticamente al hardware de la máquina donde corra.
3. **Trazabilidad Científica**: En una tesis es vital poder demostrar cómo se alteraron los datos crudos. El archivo `manifest.json` y el modelo declarativo `.yaml` funcionan en conjunto como un historial innegable de metodología.
