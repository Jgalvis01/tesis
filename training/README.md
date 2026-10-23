# Módulo de Entrenamiento — Clasificación de Melanoma (HAM10000)

Clasificación de lesiones cutáneas en 7 clases usando transfer learning con
DenseNet121, ResNet50, MobileNetV3 y variantes CNN-BiLSTM sobre ImageNet.

## Guía completa

Para ejecutar el flujo completo, desde la preparación del entorno y los splits hasta
E1–E7, evaluación, TTA y exportación, consultar:

- [GUIA_FLUJO_ENTRENAMIENTO.md](GUIA_FLUJO_ENTRENAMIENTO.md)

La guía indica el orden obligatorio: ejecutar primero E1 con protocolo B y
verificar el gate de sanidad antes de lanzar los experimentos restantes.

## Arquitecturas soportadas

| Arquitectura | Backbone | Fine-tuning prefix | Head |
|-------------|----------|-------------------|------|
| `densenet121` | DenseNet121 | `conv4_block` (~35% backbone) | GAP → Dropout(0.3) → Dense(256) → Dropout(0.2) → Dense(7) |
| `resnet50` | ResNet50 | `conv4_block` | Mismo |
| `mobilenetv3` | MobileNetV3Large | `expanded_conv_12` | Mismo |

## Instalación rápida (equipo con GPU NVIDIA)

```bash
# 1. Crear entorno virtual
cd training
python -m venv venv
source venv/bin/activate  # Linux/WSL2
# .\venv\Scripts\activate  # Windows

# 2. Instalar dependencias (GPU NVIDIA)
pip install tensorflow[and-cuda]>=2.15.0
pip install -r requirements.txt

# 3. (Opcional) Ajustar rutas del dataset
cp .env.example .env
# Editar .env con las rutas correctas

# 4. Verificar entorno
python scripts/check_env.py
```

## Uso

### Entrenar
```bash
# Entrenar DenseNet121 (default)
python train.py

# Especificar arquitectura
python train.py --architecture resnet50

# Overrides de batch size y épocas
python train.py --architecture mobilenetv3 --batch-size 16 --epochs 50

# Sin imágenes aumentadas
python train.py --no-augmented
```

### Reanudar entrenamiento interrumpido
```bash
python train.py --resume experiments/densenet121_20260924_164200
```
Detecta automáticamente la fase completada y continúa.

### Evaluar un modelo
```bash
python evaluate.py experiments/densenet121_20260924_phase2/best_model.keras \
    --architecture densenet121
```

### Exportar para deployment
```bash
python export.py experiments/densenet121_20260924_phase2/best_model.keras
```
Genera en `deployment/`: `.keras`, `.tflite`, `saved_model/`, `model_config.json`, `label_map.json`.

### Comparar arquitecturas
```bash
python train.py --compare
```

## Estructura del dataset

El `DatasetLoader` soporta dos formatos:

### Modo `class_folders` (recomendado para GPU local)
```
data_dir/
├── akiec/   *.png
├── bcc/     *.png
├── bkl/     *.png
├── df/      *.png
├── mel/     *.png
├── nv/      *.png
└── vasc/    *.png
```
Puedes generar esta estructura desde las imágenes preprocesadas con:
```bash
python scripts/prepare_colab_data.py
```

### Modo `preprocessing` (usa módulos de preprocessing/)
Lee imágenes planas + metadata CSV vinculada por el módulo de curación.

El modo se auto-detecta, o se puede forzar en `config/training_config.yaml`:
```yaml
data_mode: "class_folders"  # auto | preprocessing | class_folders
```

## Configuración

Archivo principal: [`config/training_config.yaml`](config/training_config.yaml)

Principales opciones:
- `architecture`: resnet50, densenet121, mobilenetv3
- `data_mode`: auto, preprocessing, class_folders
- `batch_size`: Ajustar según VRAM (8GB→16, 12GB→32, 24GB→64)
- `max_epochs`: Gobernado por EarlyStopping
- `mixed_precision`: auto | true | false

Override por variable de entorno: `DATA_DIR`, `AUGMENTED_DIR`, `METADATA_CSV`.

## Estado validado

El entorno local fue validado el 22 de octubre de 2026 con Python 3.12.3,
TensorFlow 2.21.0, Keras 3.15.1 y una NVIDIA RTX A4000. E1_B se ejecutó con
10.015 imágenes y protocolo agrupado. La evaluación histórica reportó
accuracy 0.5947, balanced accuracy 0.5742, Macro-F1 0.5149 y sensibilidad MEL
0.8365, pero aplicó un postprocesado MEL cuya ruta no quedó definida; no es
comparable con argmax puro. La adenda v1.3 ejecutó r1–r6 solo en validation y
ninguna pasó el gate. Los resultados están en
`experiments/densenet121_20261022_170402/`.

El flujo oficial **no consume** `data/augmented/`. Esa carpeta se conserva como
artefacto histórico; el entrenamiento usa imágenes originales y augmentación
online en train.

## Flujo de entrenamiento

```
Fase 1 — Cabezal (backbone congelado)
  └─ Adam(lr=1e-3), EarlyStopping(patience=5, val_macro_f1)
  └─ Guarda best_model.keras en experiments/<run>_phase1/

Fase 2 — Fine-tuning (bloques superiores descongelados)
  └─ Adam(lr=1e-4), EarlyStopping(patience=12, val_macro_f1)
  └─ Guarda best_model.keras en experiments/<run>_phase2/

Evaluación sobre test set
  └─ classification_report, confusion_matrix, métricas en JSON
```

## Historial de cambios

- 2026-10-22: Añadido el estado reproducible del entorno y de E1_B, con métricas, hash de split y motivo del bloqueo de E2–E7. Retirada la descripción de tres arquitecturas: el registro actual también soporta CNN-BiLSTM y DenseNet121-BiLSTM. Documentado que `data/augmented/` ya no se consume.
