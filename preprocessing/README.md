# Pipeline de Preprocesamiento de Imágenes Cutáneas (HAM10000, ISIC, PH2)

Este módulo implementa una arquitectura escalable para la ingesta, curación, preprocesamiento y aumento de datos de bases de imágenes de lesiones cutáneas, preparándolas para el entrenamiento de modelos de Deep Learning.

## Estructura Principal

```text
preprocessing/
├── config/                 # Configuraciones globales YAML
├── data/
│   ├── raw/                # Imágenes originales separadas por dataset
│   ├── interim/            # Imágenes validadas temporalmente
│   ├── processed/          # Imágenes listas tras el preprocesamiento
│   └── augmented/          # Imágenes con aumento de datos (solo entrenamiento)
├── src/
│   ├── ingestion/          # Carga y validación de imágenes
│   ├── curation/           # Adaptadores de datasets, deduplicación y particiones
│   ├── preprocessing/      # Redimensionado, denoise, CLAHE, normalización y ROI
│   ├── augmentation/       # Transformaciones geométricas, fotométricas y artefactos
│   ├── pipeline/           # Orquestador del flujo y carga de config
│   ├── io/                 # Lectura/escritura y generación de manifest JSON/CSV
│   └── utils/              # Herramientas de logging y visualización (QA)
└── scripts/
    └── run_preprocessing.py # Punto de entrada CLI
```

## Primeros Pasos: Instalación

1.  **Crear un entorno virtual de Python** (recomendado Python 3.10+):
    Si usas `venv` (viene con Python):
    ```bash
    python -m venv venv
    ```
    Activa el entorno:
    - En Windows: `.\venv\Scripts\activate`
    - En Linux/Mac: `source venv/bin/activate`

2.  **Instalar dependencias**:
    Asegúrate de estar dentro del directorio `preprocessing` y ejecuta:
    ```bash
    pip install -r requirements.txt
    ```

## Cómo Probarlo y Ejecutarlo

El punto de entrada principal es el script `run_preprocessing.py` ubicado en la carpeta `scripts/`. Este script puede recibir como parámetro tanto un **archivo de imagen única** (modo inferencia) o una **carpeta entera** (modo batch).

### 1. Configurar el Pipeline

Antes de ejecutar, revisa el archivo de configuración `config/pipeline_config.yaml`. Aquí puedes:
*   Activar/desactivar etapas como reducción de ruido (`denoise`), mejora de contraste (`contrast`) o normalización (`normalize`).
*   Modificar las transformaciones de `augmentation` y sus límites.
*   Seleccionar la estrategia de redimensionado (ej. padding para mantener *aspect ratio*).

### 2. Ejecución para una Sola Imagen (Modo Inferencia / Prueba Rápida)

Si quieres probar si las funciones andan con una imagen de ejemplo, puedes usar:

```bash
python scripts/run_preprocessing.py "ruta/a/tu/imagen_de_prueba.jpg"
```

El orquestador de la arquitectura la pasará por la secuencia activa configurada en el YAML.

### 3. Ejecución por Lotes (Modo Entrenamiento)

Para procesar un dataset entero (ej. HAM10000):
1.  Deposita el dataset crudo en `data/raw/ham10000/`.
2.  Asegúrate de tener el archivo de metadatos (ej. `HAM10000_metadata.csv`) para que el adaptador lo pueda leer.
3.  Ejecuta el pipeline pasándole la carpeta:

```bash
python scripts/run_preprocessing.py "data/raw/ham10000"
```

*Nota: Por el diseño actual, todas las salidas y resúmenes de advertencias quedan registrados en el archivo de log dentro de `logs/preprocessing.log` y en el `manifest` correspondiente.*

## Ejecución validada con HAM10000

El 22 de octubre de 2026 se procesó el dataset local ubicado originalmente en
`archive/`, con 10.015 imágenes y `HAM10000_metadata.csv`. El comando se
ejecutó desde este módulo para que las rutas relativas de configuración fueran
correctas:

```bash
cd preprocessing
python scripts/run_preprocessing.py data/raw/ham10000 \
  --config config/pipeline_config.yaml \
  --workers 8
```

Resultado: 10.015 imágenes procesadas, 0 errores, salida en
`data/processed/ham10000/` y `manifest.json` generado.

La carpeta `data/augmented/` no participa en los experimentos oficiales de
training actuales; el entrenamiento aplica augmentación online sobre las
imágenes procesadas originales.

## Historial de cambios

- 2026-10-22: Documentada la ejecución real de HAM10000: 10.015 imágenes
  procesadas sin errores mediante 8 workers y manifest generado. Aclarado que
  la salida procesada es la fuente del entrenamiento y que la augmentación
  offline no se consume en el flujo oficial.

## Arquitectura por Módulos

*   **Curación y Adaptadores (`src/curation`)**: Aísla las diferencias entre datasets. Agregar un dataset nuevo solo requiere crear un nuevo *Adapter*, el resto del código no se toca.
*   **Orquestador (`src/pipeline/orchestrator.py`)**: Coordina las etapas y lee la configuración. Garantiza que la inferencia y el entrenamiento pasen exactamente por el mismo código para evitar inconsistencias en producción.
*   **Ablation Studies**: El sistema genera un `manifest` (ver `src/io/manifest.py`) de todo lo procesado. Desactivando reglas desde `pipeline_config.yaml` puedes re-generar los datos rápidamente para comparar si un filtro en particular mejora la red neuronal.
