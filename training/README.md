# Módulo de Entrenamiento (`training/`)

Documentación conceptual, recetas y flujo experimental en [`../docs/guia_flujo_entrenamiento.md`](../docs/guia_flujo_entrenamiento.md), [`../docs/training.md`](../docs/training.md) y [`../docs/03_model_architecture_and_training.md`](../docs/03_model_architecture_and_training.md).

## Instalación

```bash
cd training
python3 -m venv venv
source venv/bin/activate
pip install "tensorflow[and-cuda]>=2.15.0"
pip install -r requirements.txt
python scripts/check_env.py
```

## Comandos

### 1. Verificación y pruebas
```bash
cd training
python scripts/check_env.py
python scripts/preflight.py --experiment E1_B
pytest -m "not slow"
pytest -m slow tests/test_overfit.py
python scripts/smoke.py
```

### 2. Suite de entrenamiento multi-semilla (`main_v1`, Fase D)
```bash
cd training
# Ver plan de ejecución (5 arquitecturas × 3 semillas)
python scripts/run_suite.py --suite main_v1 --dry-run

# Lanzar en segundo plano (logs limpios verbose=2)
nohup python scripts/run_suite.py --suite main_v1 > ../suite.log 2>&1 &
tail -n 20 ../suite.log

# Generar reporte consolidado de validación
python scripts/run_suite.py --suite main_v1 --report
```

### 3. Evaluación final única sobre test (Fase E, tras congelar tag `suite-main-v1-frozen`)
```bash
cd training
python scripts/run_suite.py --suite main_v1 --phase-e
```

### 4. Entrenamiento, evaluación y exportación individual
```bash
cd training
# Entrenar una corrida individual sin tocar test
python train.py --architecture densenet121 --config config/recipes/pretrained_v1.yaml --skip-test

# Evaluar un checkpoint con argmax puro
python evaluate.py experiments/<run_dir>/best_model.keras --architecture densenet121

# Verificar gate sobre un resumen JSON
python scripts/check_gate.py experiments/<run_dir>

# Exportar modelo para despliegue
python export.py experiments/<run_dir>/best_model.keras
```
