# Archivo de Código y Scripts Históricos (`archive/`)

Este directorio conserva implementaciones históricas retiradas del flujo activo para mantener trazabilidad sin contaminar los módulos de producción:

- `notebooks_colab/`: cuadernos exploratorios de Google Colab (split no agrupado y aumento offline).
- `scripts_diag_E1B/`: scripts puntuales utilizados durante el diagnóstico de la corrida histórica `E1_B` (`diagnose_e1b.py`, `diagnose_e1b_adenda.py`, `run_v13.py`, `compile_v13_report.py`).
- `legacy_offline_augmentation/`: motor de aumento offline con Albumentations (`engine.py`, `geometric.py`, `photometric.py`, `class_balancer.py`) y su CLI (`run_augmentation.py`). El flujo oficial aplica aumento online determinístico por semilla en `tf.data`.
- `split_generator.py`: generador previo de particiones en `preprocessing/`; reemplazado por la fuente única `training/src/data/splits.py`.
- `focal_loss.py`: implementaciones de Focal Loss retiradas del código activo (el entrenamiento usa exclusivamente `SparseCategoricalCrossentropy`).

