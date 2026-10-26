# Módulo de Preprocesamiento (`preprocessing/`)

Documentación conceptual y detalles de diseño en [`../docs/01_preprocessing.md`](../docs/01_preprocessing.md) y [`../docs/arquitectura.md`](../docs/arquitectura.md).

## Instalación

```bash
cd preprocessing
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Comandos

### Procesar dataset completo por lotes (HAM10000)
```bash
cd preprocessing
python scripts/run_preprocessing.py data/raw/ham10000 \
    --config config/pipeline_config.yaml \
    --workers 8
```
Salida: imágenes PNG `uint8` `[0, 255]` de `224×224` en `data/processed/ham10000/` y `manifest.json`.

### Procesar una sola imagen (inferencia)
```bash
cd preprocessing
python scripts/run_preprocessing.py ruta/a/imagen.jpg \
    --config config/pipeline_config.yaml
```

### Pruebas unitarias del módulo
```bash
cd preprocessing
pytest tests/ -q
```
