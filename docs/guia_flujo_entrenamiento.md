# Guía del Flujo de Entrenamiento y Evaluación (Fases C, D y E)

Esta guía describe el flujo operativo vigente para el entrenamiento, selección en validación y evaluación final única sobre el conjunto de test en HAM10000.

> **Nota histórica sobre E1_B:**
> La corrida histórica `densenet121_20261022_170402` reportó en test `accuracy=0.5947` y `MEL recall=0.8365` porque `train.py` aplicaba por defecto un umbral `mel_threshold=0.17`. Esas cifras **no son comparables con `argmax` puro**. El punto de referencia en validación con `argmax` puro es la receta **r3** (`pretrained_v1.yaml`: `val accuracy=0.8064`, `val balanced_acc=0.6869`, `val Macro-F1=0.6854`). La corrida `r6` (muestreo balanceado) colapsó (`val balanced_acc=0.3357`) y fue retirada del código activo. Véase [`resultados/E1B_diagnostico.md`](resultados/E1B_diagnostico.md).

---

## 1. Reglas de Gobernanza Experimental

1. **Partición principal (Protocolo B):** split agrupado por `lesion_id` (`training/splits/ham10000_grouped_seed42.csv`, 7.153 train / 1.431 val / 1.431 test, `split_hash=6fe64fac8a2a80c1`). Ninguna lesión aparece en más de una partición.
2. **Prohibición de uso del conjunto de test durante desarrollo y entrenamiento:** todas las corridas individuales y la suite `main_v1` (Fase D) evalúan exclusivamente sobre `val`.
3. **Evaluación por defecto:** `argmax` puro. Cualquier ajuste de punto de operación (`mel_threshold`), TTA o corrección de priors debe activarse explícitamente y queda registrado en `summary.json`.
4. **Gate de validación por modelo:**
   - Con `argmax` puro en `val`: `accuracy >= 0.80`, `Macro-F1 >= 0.65`, `balanced_accuracy >= 0.65`.
   - En el punto de operación de melanoma elegido en `val` (Fase E.1): `mel_recall >= 0.65` manteniendo los criterios del gate.

---

## 2. Fase C — Recetas y Arquitecturas

Las configuraciones oficiales viven en `training/config/recipes/`:

| Arquitectura | Receta | `preprocess_fn` | Rango post-pipeline | Estrategia |
|---|---|---|---|---|
| `densenet121` | `pretrained_v1.yaml` | `densenet.preprocess_input` (Torch) | `[-2.12, 2.65]` | 2 fases (cabeza GAP + Dense 256; FT `all_except_bn`) |
| `resnet50` | `pretrained_v1.yaml` | `resnet50.preprocess_input` (Caffe BGR) | `[-124, 151]` | 2 fases (cabeza GAP + Dense 256; FT `all_except_bn`) |
| `mobilenetv3` | `pretrained_v1.yaml` | Identidad (`include_preprocessing=True`) | `[0, 255]` | 2 fases (cabeza GAP + Dense 256; FT `all_except_bn`) |
| `densenet121_bilstm` | `pretrained_v1.yaml` | `densenet.preprocess_input` (Torch) | `[-2.12, 2.65]` | 2 fases (`Conv2D(256,1)` + 49 tokens BiLSTM; FT `all_except_bn`) |
| `cnn_bilstm` | `scratch_v1.yaml` | `tf.image.per_image_standardization` | media ≈ 0, std ≈ 1 | 1 fase desde cero (100 épocas, `cosine_warmup` a `1e-3`) |

- **Receta `pretrained_v1.yaml` (r3):** `batch_size=64`, pesos `sqrt_balanced`, pérdida `SparseCategoricalCrossentropy`. Fase 1: `lr=3e-4`, hasta 15 épocas (`patience=5`). Fase 2: `cosine_warmup` (`1e-5 → 5e-5 → 1e-6`, `warmup_epochs=2`, 40 épocas), `bn_trainable=False`, `EarlyStopping(patience=15, start_from_epoch=20, monitor="val_macro_f1", mode="max")`.
- **Receta `scratch_v1.yaml`:** `batch_size=64`, `Adam(clipnorm=1.0)`, `cosine_warmup` (`1e-5 → 1e-3` en 3 épocas, decaimiento coseno a `1e-5` en 100 épocas), `sqrt_balanced`, `EarlyStopping(patience=20, start_from_epoch=30, monitor="val_macro_f1", mode="max")`.

---

## 3. Verificaciones Previas (Fase B)

Antes de lanzar la suite, verificar que pasen todas las pruebas unitarias, el test de sobreajuste en 64 imágenes y el smoke test en las 5 arquitecturas:

```bash
source training/venv/bin/activate
cd training
pytest -m "not slow"
CUDA_VISIBLE_DEVICES=-1 pytest -m "not slow"
pytest -m slow tests/test_overfit.py
python scripts/smoke.py
```

Los resultados de esta verificación quedan documentados en [`resultados/auditoria_B.md`](resultados/auditoria_B.md).

---

## 4. Fase D — Ejecución de la Suite (`main_v1`)

La suite entrena las 5 arquitecturas con las semillas `42, 43, 44` en orden `seed_major` (15 corridas en total), guardando artefactos en `training/experiments/suite_main_v1/<arch>/seed<N>/` sin tocar `test`:

```bash
cd training
# 1. Inspeccionar el plan de ejecución
python scripts/run_suite.py --suite main_v1 --dry-run

# 2. Ejecutar en segundo plano
nohup python scripts/run_suite.py --suite main_v1 > ../suite.log 2>&1 &

# 3. Monitorear avance
tail -n 20 ../suite.log

# 4. Generar tabla resumen de validación al finalizar las 15 corridas
python scripts/run_suite.py --suite main_v1 --report
```

> **Parada obligatoria al finalizar Fase D:** revisar el reporte de validación (`docs/resultados/suite_main_v1.md` y `training/experiments/suite_main_v1/suite_summary.csv`) y esperar confirmación antes de crear el tag `suite-main-v1-frozen` o ejecutar la Fase E.

---

## 5. Fase E — Selección de Punto de Operación en Validación y Evaluación Única en Test

Solo tras la confirmación del usuario y habiendo etiquetado el commit actual con `git tag suite-main-v1-frozen`:

```bash
git tag suite-main-v1-frozen
cd training
python scripts/run_suite.py --suite main_v1 --phase-e
```

El comando `--phase-e`:
1. Verifica que `suite-main-v1-frozen` apunte a `HEAD`, que existan los 15 `DONE.json` y que no exista `phase_e/TEST_DONE.json`.
2. Con `val_probs.npy` y `val_labels.npy` exclusivamente:
   - Barre el umbral `t` de melanoma en `[0.05, 0.60]` (paso `0.01`) seleccionando el punto que maximiza `val_macro_f1` cumpliendo los 4 criterios del gate (o reportando la frontera si ninguno alcanza los 4 simultáneamente).
   - Evalúa TTA (4 flips) y el ensemble por semilla en validación.
   - Selecciona la arquitectura ganadora y persiste `phase_e/mel_operating_point.json`.
3. Abre el conjunto de test **una sola vez**, evalúa las 15 corridas y los 3 ensembles, escribe `phase_e/TEST_DONE.json` y actualiza [`resultados/suite_main_v1.md`](resultados/suite_main_v1.md).

---

## Historial de cambios

- **2026-10-26:** Reescrita y movida desde `training/GUIA_FLUJO_ENTRENAMIENTO.md` a `docs/guia_flujo_entrenamiento.md` para reflejar las Fases B–E, las recetas `pretrained_v1` (r3) y `scratch_v1`, la suite `main_v1` (5 arquitecturas × 3 semillas) y el protocolo de evaluación única de test en Fase E. Documentado el hallazgo sobre `mel_threshold=0.17` en E1_B y el descarte de `r6`.
