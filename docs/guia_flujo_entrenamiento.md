# Guía del Flujo de Entrenamiento y Evaluación (Fases C, D, E y E2)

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

## 5. Fase E — Preregistro en Validación y Evaluación Única en Test

> **Estado: CERRADA.** Ejecutada una sola vez el 2026-10-27 sobre el tag `suite-main-v1-frozen` (`9fd4561`). Resultado en [`resultados/fase_e_test.md`](resultados/fase_e_test.md). No se reevalúa test, no se reentrena y no se cambian umbrales; `--force-retest` exige `--retest-reason` y no debe usarse.

Flujo seguido:

```bash
# 1. Verificación previa al tag (val re-predicho vs. guardado; 15/15 PASS)
python training/scripts/verify_val_predictions.py
# 2. Dry-run: guardas, ENS-9, secundarios y t provisional, sin escribir nada ni abrir test
python training/scripts/run_suite.py --suite main_v1 --phase-e --dry-run
# 3. Congelar y ejecutar
git tag suite-main-v1-frozen
python training/scripts/run_suite.py --suite main_v1 --phase-e
# 4. Informe final a partir de los archivos guardados (sin nueva inferencia)
python training/scripts/report_phase_e.py
```

El comando `--phase-e`:
1. Verifica que `suite-main-v1-frozen` apunte a `HEAD`, que existan los 15 `DONE.json` y que no exista `phase_e/TEST_DONE.json`.
2. Antes de abrir test, con `last_model.keras` y sin TTA:
   - Re-predice val con `predict_last_model_on_split` (la misma función que test) y lo guarda en `phase_e/val_repredicted/`.
   - Construye el candidato principal **ENS-9** (`densenet121`, `mobilenetv3`, `densenet121_bilstm` × 3 semillas) y los secundarios (15 individuales, 5 ensembles por arquitectura, `ens_4_pretrained`, `ens_all_5`).
   - Fija el umbral MEL por la regla del punto medio: intervalo contiguo de `t` en `[0.05, 0.60]` (paso `0.01`) que cumple los 4 criterios del gate en val; `t` = punto medio redondeado a `0.01` (si no hay intervalo, `argmax`). Registra también el resultado con `val_last_probs.npy` como referencia.
   - Escribe `phase_e/preregistro.json` (y `mel_operating_point.json`).
3. Abre el conjunto de test **una sola vez**, evalúa principal y secundarios y escribe `phase_e/TEST_DONE.json`.

**Resultado (ENS-9, `t = 0.20`, intervalo `[0.12, 0.27]`):** test accuracy `0.8022`, balanced accuracy `0.6127`, Macro-F1 `0.6484`, sensibilidad MEL `0.7044`. **Gate en test no alcanzado (2/4).**

> **Nota sobre float16:** la inferencia en `mixed_float16` no es bit-reproducible entre procesos (Δ de probabilidad hasta ~1e-2). Por eso la verificación previa compara decisiones (`argmax >= 1,428/1,431`, `|ΔMacro-F1| <= 0.001`) y el umbral se calcula con val re-predicho. Véase [`resultados/verificacion_prediccion_val.md`](resultados/verificacion_prediccion_val.md).

---

## 6. Fase E2 — Selección del Mejor Modelo Individual a 384 px (Adenda v7.0)

> **Estado: CERRADA.** Segundo y último uso del test B, ejecutado el 2026-11-04 sobre el tag `suite-main-v2-frozen` (`28aec4d`). Resultado en [`resultados/fase_e2_test.md`](resultados/fase_e2_test.md). `--force-retest` exige `--retest-reason` y no debe usarse.

Candidatos: `mobilenetv3`, `efficientnetv2s` y `densenet121` con la receta `pretrained_v2` (384 px), semilla 42 de `suite_main_v2_screen/` y semillas 43/44 de `suite_main_v2/`. `convnext_tiny` quedó descartado en el cribado. No se combinan modelos.

```bash
cd training
# 1. Estado de guardas y candidatos (no escribe nada ni abre test)
python scripts/phase_e2.py --dry-run
# 2. Preregistro solo en val: re-predicción de val (9/9), selección, semilla desplegable, T y puntos de operación
python scripts/phase_e2.py --preregister      # -> suite_main_v2/phase_e2/preregistro.json (+ copia en docs/resultados/fase_e2/)
# 3. Commit del preregistro y tag
git tag suite-main-v2-frozen
# 4. Evaluación única en test (tag = HEAD, preregistro idéntico al del tag, sin TEST_DONE.json)
python scripts/phase_e2.py --test
# 5. Informe y figura a partir de los archivos guardados
python scripts/report_phase_e2.py
```

Regla de selección (val): Macro-F1 medio de 3 semillas; margen δ = √(media de las varianzas entre semillas); filtro de brecha accuracy − Macro-F1 > 0.15; desempate por AUC MEL (y por parámetros si la diferencia es < 0.005). Desplegable: semilla de Macro-F1 mediano. Temperatura ajustada en val; puntos de operación (equilibrado, alta sensibilidad ≥ 0.80, Youden) sobre val calibrado.

**Resultado:** gana MobileNetV3 (empate con EfficientNetV2-S dentro de δ = 0.0112, desempate por AUC MEL). Desplegable `mobilenetv3/seed44`, T = 3.2933. Test `argmax`: Macro-F1 `0.6473`, balanced accuracy `0.6172`, accuracy `0.8176`, AUC MEL `0.9027`. **Gate en test no alcanzado (1/4).**

> **Nota:** la temperatura no cambia el `argmax`, pero con 7 clases sí cambia ligeramente la AUC MEL (Δ entre −0.002 y −0.005 en val); se registra por corrida en el preregistro.

---

## Historial de cambios

- **2026-11-04:** Añadida la sección 6 (Fase E2, Adenda v7.0): flujo de `phase_e2.py` (dry-run, preregistro en val, tag `suite-main-v2-frozen`, test único) y `report_phase_e2.py`, y su resultado: MobileNetV3, desplegable `seed44`, gate en test no alcanzado (1/4).

- **2026-10-27:** Sección 5 reescrita para reflejar la Fase E tal como se ejecutó (val re-predicho, ENS-9, regla del punto medio, sin TTA, dry-run, `verify_val_predictions.py`, `report_phase_e.py`) y su estado final: cerrada, `t = 0.20`, gate en test no alcanzado (2/4). Retirada la descripción anterior (TTA, maximización de Macro-F1, actualización de `suite_main_v1.md`), que no correspondía al código.
- **2026-10-26:** Reescrita y movida desde `training/GUIA_FLUJO_ENTRENAMIENTO.md` a `docs/guia_flujo_entrenamiento.md` para reflejar las Fases B–E, las recetas `pretrained_v1` (r3) y `scratch_v1`, la suite `main_v1` (5 arquitecturas × 3 semillas) y el protocolo de evaluación única de test en Fase E. Documentado el hallazgo sobre `mel_threshold=0.17` en E1_B y el descarte de `r6`.
