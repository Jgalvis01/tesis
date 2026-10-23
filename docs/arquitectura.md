# Arquitectura del Proyecto

## Descripción
Estructura general del proyecto de tesis: clasificación de lesiones cutáneas (melanoma) usando CNNs sobre el dataset HAM10000.

## Elementos

### Estructura de carpetas
```
tesis/
├── preprocessing/              # Pipeline de preprocesamiento de imágenes
│   ├── config/                 # pipeline_config.yaml
│   ├── data/{raw,processed,augmented}/
│   ├── src/{ingestion,curation,preprocessing,augmentation,pipeline,io,utils}/
│   ├── scripts/                # run_preprocessing.py, run_augmentation.py
│   └── requirements.txt
├── training/                   # Entrenamiento, evaluación y exportación de modelos
│   ├── config/                 # training_config.yaml
│   ├── src/
│   │   ├── data/               # DatasetLoader, class_weights
│   │   ├── models/             # ModelRegistry + builders (DenseNet121, ResNet50, MobileNetV3)
│   │   ├── training/           # Trainer (2 fases), callbacks, loss_functions
│   │   ├── evaluation/         # Métricas, comparador
│   │   └── utils/              # GPU, seeds
│   ├── train.py                # CLI principal de entrenamiento
│   ├── evaluate.py             # Evaluación independiente
│   ├── export.py               # Exportación para deployment
│   ├── scripts/
│   │   └── check_env.py        # Verificación del entorno GPU
│   ├── experiments/            # Resultados por corrida (gitignored)
│   ├── requirements.txt
│   └── .env.example
├── docs/                       # Documentación del proyecto
├── .gitignore
└── README.md
```

### Flujo general
```
PC Local (preprocessing)
  └─ run_preprocessing.py       # Redimensionar, denoise, CLAHE
  └─ run_augmentation.py        # Artefacto opcional/histórico; no usado en E1_B

Equipo con GPU NVIDIA (training)
  └─ train.py                   # Carga datos, entrena con GPU
  └─ evaluate.py                # Evalúa sobre test set
  └─ export.py                  # Exporta para deployment
```

### Patrones de diseño
- **Registry Pattern**: ModelRegistry mapea nombre → builder de arquitectura
- **Strategy Pattern**: Cada etapa de preprocessing es intercambiable
- **Adapter Pattern**: HAM10000Adapter traduce metadata a esquema común
- **Config-driven**: Comportamiento controlado por YAML, no hardcodeado

### Decisiones técnicas
- **Normalización delegada al consumidor**: Las imágenes se guardan en disco como uint8 [0,255]. La normalización específica del backbone (`preprocess_input`) se aplica on-the-fly en `DatasetLoader` para soportar múltiples arquitecturas sin duplicar el dataset.
- **Augmentación online**: Se entrenan las imágenes originales y se aplican transformaciones aleatorias en cada época. `data/augmented/` se conserva como artefacto histórico, pero no participa en los experimentos reproducibles.
- **Carga entre módulos**: El loader importa explícitamente `preprocessing.src.*`
  desde la raíz del proyecto para evitar el conflicto entre los dos paquetes
  internos llamados `src`.
- **Transfer learning en 2 fases**: (1) Cabezal con backbone congelado → (2) Fine-tuning de los últimos bloques. BatchNorm en modo inferencia durante fine-tuning.
- **Monitoreo por val_macro_f1**: las métricas macro evitan que la clase NV domine la selección del checkpoint.

## Convenciones
- Un módulo por responsabilidad (preprocessing, training)
- Cada módulo tiene su propio `requirements.txt` y entorno virtual
- Scripts CLI en `scripts/` o en la raíz del módulo
- Configuración en YAML con override por CLI y variables de entorno
- Notebooks solo como referencia, no como código ejecutable oficial

## Historial de cambios

- 2026-10-22: Documentada la ejecución real de E1_B, la integración validada entre `training` y `preprocessing` y el uso de 10.015 imágenes procesadas. La augmentación offline dejó de formar parte del flujo oficial; se conserva únicamente como artefacto histórico.
- 2026-10-21: Documentados los splits persistidos por lesión/imagen, el pipeline original-only, la selección por Macro-F1 y las arquitecturas CNN-BiLSTM.
- 2026-09-29: Creado. Documentación de la estructura post-migración a GPU NVIDIA local. Añadida sección de patrones de diseño y decisiones técnicas.
