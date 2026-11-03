# Protocolo A — Split por imagen y comparación con el paper (Adenda v5.0)

> **Advertencia.** Todas las cifras del Protocolo A llevan la etiqueta **"con fuga potencial"**: el split `ham10000_random_seed42.csv` parte por imagen, de modo que fotos de una misma lesión pueden quedar en train y en val/test. El Protocolo A existe solo para contrastar con el paper de referencia. El resultado de la tesis sigue siendo el del **Protocolo B** (`suite_main_v1`, agrupado por `lesion_id`, `docs/resultados/fase_e_test.md`).

- **Suite:** `paper_A_v1` — `cnn_bilstm` (`scratch_v1`) y `densenet121` (`pretrained_v1`) × semillas `42, 43, 44`; entrenamiento en commit `5efd64f` (6/6 `DONE.json`).
- **Evaluación de test:** única (`TEST_DONE.json`, 2026-11-03 17:52:08); `last_model.keras`, `argmax`, sin umbral, sin TTA, sin ninguna selección en val. Se ejecutó sobre `5efd64f` con `eval_paper_a.py` modificado y aún sin commitear; esa versión queda en el commit de cierre.
- **Test:** `N = 1,503`; val `N = 1,502`. Media ± desviación estándar poblacional (3 semillas).

---

## 1. Registro de ejecución

- **27-oct-2026, primera ejecución (18:49):** un corte de luz detuvo el equipo hacia las 19:22, durante la corrida `cnn_bilstm/seed42` (época ~92 de 100). El sistema se reinició a las 19:22.
- **Tras el corte:** quedaron **dos ejecuciones de `run_suite` simultáneas** (iniciadas 19:29 y 19:34) escribiendo en el mismo directorio. Ambas se descartaron. Sus restos, más la corrida cortada, están archivados en `training/experiments/_interrumpidas_paper_A/` (`cnn_bilstm_2026-10-27_1929/`, `cnn_bilstm_2026-10-27_1934/`, `mezcla_2026-10-27_1945/`), junto con `cambios_agente_2026-10-27_1952.patch`. Ningún resultado de esas ejecuciones se usa aquí.
- **Relanzamiento limpio:** con un solo proceso hacia las 19:53–19:54 (primer `[START]` del log: 19:53:13). Las 6 corridas terminaron con `DONE.json` (commit `5efd64f`, última a las 21:26). Los resultados se respaldaron en la rama `resultados-paper-a`.
- **Verificación previa a test:** los 6 `last_model.keras` cargan. Se re-predijo val con la misma función que se usó en test y se comparó con `val_last_probs.npy` (criterio de la Adenda v3.4 adaptado a N = 1,502: `argmax` igual en ≥ 1,499 y etiquetas en el mismo orden). Resultado: **6/6 PASS** (mínimo 1,501/1,502 `argmax` iguales; Δmax de probabilidad ≤ 0.0078). **Desviación del criterio:** la primera pasada exigía además |ΔMacro-F1| ≤ 0.001; `densenet121/seed44` dio |ΔMacro-F1| = 0.0024 por un único cambio de `argmax` en un casi empate `akiec`/`bcc` (`ISIC_0031263`: 0.4984 frente a 0.4975 re-predicho; 0.4967 frente a 0.4993 guardado), ruido de float16 (`mixed_precision`). Ese sub-criterio pasó a informativo antes de abrir test.

## 2. Medida de fuga del split A

| Partición | Imágenes con `lesion_id` en train | Melanomas con `lesion_id` en train |
|---|---:|---:|
| Val | 523 / 1,502 (**34.8%**) | 111 / 167 (**66.5%**) |
| Test | 543 / 1,503 (**36.1%**) | 106 / 167 (**63.5%**) |

Lesiones únicas de test con alguna imagen en train: 512 / 1,429 (35.8%). La fuga en melanoma es ~1.8 veces la global: en HAM10000 las lesiones MEL tienen 2.13 imágenes por lesión de media, frente a 1.49 en `nv` (67% de los datos). Fuga en test por clase: `bcc` 70.1%, `mel` 63.5%, `bkl` 50.3%, `df` 41.2%, `akiec` 36.7%, `vasc` 31.8%, `nv` 26.6%.

## 3. Protocolo A frente a Protocolo B

Val: última época (`val_last_probs.npy`), `argmax`. Test B: corridas individuales de `fase_e_test.md` §3.2. Las cifras de A se marcan como **con fuga potencial**. Los splits difieren (val A 1,502 / test A 1,503 imágenes; val B 1,431 / test B 1,431), así que la comparación es entre protocolos y no sobre las mismas imágenes.

| Arquitectura | Partición | Protocolo | Accuracy | Balanced acc | Macro-F1 | Sens. MEL | AUC MEL |
|---|---|---|---:|---:|---:|---:|---:|
| `cnn_bilstm` | Val | A (con fuga potencial) | 0.7772 ± 0.0044 | 0.6142 ± 0.0303 | 0.6144 ± 0.0129 | 0.3513 ± 0.0231 | 0.8653 ± 0.0067 |
| `cnn_bilstm` | Val | B (agrupado por `lesion_id`) | 0.7405 ± 0.0102 | 0.5710 ± 0.0076 | 0.5643 ± 0.0151 | 0.3732 ± 0.0412 | 0.8559 ± 0.0043 |
| `cnn_bilstm` | Val | Δ (A − B) | +0.0367 | +0.0433 | +0.0501 | -0.0219 | +0.0094 |
| `cnn_bilstm` | Test | A (con fuga potencial) | 0.7680 ± 0.0082 | 0.5764 ± 0.0139 | 0.5836 ± 0.0037 | 0.3992 ± 0.0102 | 0.8662 ± 0.0013 |
| `cnn_bilstm` | Test | B (agrupado por `lesion_id`) | 0.7263 ± 0.0105 | 0.4832 ± 0.0077 | 0.4917 ± 0.0137 | 0.3816 ± 0.0385 | 0.8584 ± 0.0010 |
| `cnn_bilstm` | Test | Δ (A − B) | +0.0417 | +0.0932 | +0.0919 | +0.0176 | +0.0078 |
| `densenet121` | Val | A (con fuga potencial) | 0.8265 ± 0.0051 | 0.7458 ± 0.0035 | 0.7531 ± 0.0013 | 0.5848 ± 0.0157 | 0.9159 ± 0.0013 |
| `densenet121` | Val | B (agrupado por `lesion_id`) | 0.8074 ± 0.0055 | 0.7039 ± 0.0035 | 0.6951 ± 0.0079 | 0.4654 ± 0.0257 | 0.8859 ± 0.0046 |
| `densenet121` | Val | Δ (A − B) | +0.0191 | +0.0419 | +0.0580 | +0.1194 | +0.0300 |
| `densenet121` | Test | A (con fuga potencial) | 0.8281 ± 0.0027 | 0.6916 ± 0.0135 | 0.7160 ± 0.0139 | 0.5968 ± 0.0373 | 0.9113 ± 0.0019 |
| `densenet121` | Test | B (agrupado por `lesion_id`) | 0.7952 ± 0.0023 | 0.6129 ± 0.0047 | 0.6291 ± 0.0056 | 0.4822 ± 0.0258 | 0.8826 ± 0.0047 |
| `densenet121` | Test | Δ (A − B) | +0.0329 | +0.0787 | +0.0869 | +0.1146 | +0.0287 |

## 4. Desglose del test A por fuga (con fuga potencial)

(a) todo el test; (b) imágenes cuya lesión tiene otra foto en train; (c) imágenes sin fuga. Mismas predicciones guardadas (`test_probs.npy` + `test_image_ids.json`), sin nueva inferencia.

| Arquitectura | Subconjunto | N (MEL) | Accuracy | Balanced acc | Macro-F1 | Sens. MEL | AUC MEL |
|---|---|---:|---:|---:|---:|---:|---:|
| `cnn_bilstm` | (a) Todo el test | 1,503 (167) | 0.7680 ± 0.0082 | 0.5764 ± 0.0139 | 0.5836 ± 0.0037 | 0.3992 ± 0.0102 | 0.8662 ± 0.0013 |
| `cnn_bilstm` | (b) Lesión en train | 543 (106) | 0.6648 ± 0.0197 | 0.6023 ± 0.0172 | 0.6005 ± 0.0079 | 0.4560 ± 0.0194 | 0.8120 ± 0.0064 |
| `cnn_bilstm` | (c) Sin fuga | 960 (61) | 0.8264 ± 0.0043 | 0.5416 ± 0.0105 | 0.5441 ± 0.0010 | 0.3005 ± 0.0077 | 0.8814 ± 0.0052 |
| `cnn_bilstm` | Δ (b − c) | — | -0.1616 | +0.0608 | +0.0563 | +0.1554 | -0.0694 |
| `densenet121` | (a) Todo el test | 1,503 (167) | 0.8281 ± 0.0027 | 0.6916 ± 0.0135 | 0.7160 ± 0.0139 | 0.5968 ± 0.0373 | 0.9113 ± 0.0019 |
| `densenet121` | (b) Lesión en train | 543 (106) | 0.7587 ± 0.0040 | 0.7411 ± 0.0173 | 0.7584 ± 0.0146 | 0.6635 ± 0.0395 | 0.8885 ± 0.0058 |
| `densenet121` | (c) Sin fuga | 960 (61) | 0.8674 ± 0.0021 | 0.6568 ± 0.0234 | 0.6572 ± 0.0222 | 0.4809 ± 0.0337 | 0.9144 ± 0.0018 |
| `densenet121` | Δ (b − c) | — | -0.1086 | +0.0843 | +0.1012 | +0.1826 | -0.0259 |

Los subconjuntos (b) y (c) no tienen la misma mezcla de clases: `nv` es el 49% de (b) y el 77% de (c). Δ (b − c) combina el efecto de la fuga con el de esa mezcla. La balanced accuracy y la sensibilidad MEL promedian recalls por clase y dependen menos de la mezcla; la accuracy y el AUC MEL dependen de ella.

### 4.1 Recall por clase en test A: (b) lesión en train frente a (c) sin fuga (con fuga potencial)

Media de 3 semillas. N = imágenes de la clase en (b) / (c).

| Clase | N (b) / (c) | `cnn_bilstm` (b) | `cnn_bilstm` (c) | `densenet121` (b) | `densenet121` (c) |
|---|---:|---:|---:|---:|---:|
| `akiec` | 18 / 31 | 0.43 | 0.44 | 0.56 | 0.47 |
| `bcc` | 54 / 23 | 0.68 | 0.65 | 0.73 | 0.91 |
| `bkl` | 83 / 82 | 0.58 | 0.54 | 0.76 | 0.74 |
| `df` | 7 / 10 | 0.67 | 0.30 | 0.86 | 0.30 |
| `mel` | 106 / 61 | 0.46 | 0.30 | 0.66 | 0.48 |
| `nv` | 268 / 738 | 0.79 | 0.93 | 0.81 | 0.94 |
| `vasc` | 7 / 15 | 0.62 | 0.62 | 0.81 | 0.76 |

El efecto no es uniforme: con lesión en train sube el recall de `mel` y `df` (esta con muy pocos casos), pero baja el de `nv` y, en `densenet121`, el de `bcc`. La menor accuracy de (b) sale de las dos cosas: menos `nv` y peor recall de `nv`.

## 5. Comparación con el paper

Rajeshkumar & Chowdhary (2026), *Improved CNN with BiLSTM model for early melanoma and skin lesion classification*, Front. Artif. Intell. 9:1808770 — cifras del abstract. El paper no dice si su F1 es macro o ponderado; se muestran ambos.

| Modelo | Split | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---:|---:|---:|
| CNN-BiLSTM del paper (abstract) | Por imagen (inferido) | 94.82% | F1 = 93.35% (promedio no especificado) | |
| `cnn_bilstm`, test completo | A (con fuga potencial) | 76.80 ± 0.82% | 58.36 ± 0.37% | 76.64 ± 0.29% |
| `cnn_bilstm`, subconjunto sin fuga | A (con fuga potencial), (c) | 82.64 ± 0.43% | 54.41 ± 0.10% | 82.58 ± 0.32% |
| `cnn_bilstm`, test completo | B (agrupado por `lesion_id`) | 72.63 ± 1.05% | 49.17 ± 1.37% | 72.92 ± 0.72% |
| `densenet121`, test completo | A (con fuga potencial) | 82.81 ± 0.27% | 71.60 ± 1.39% | 83.14 ± 0.29% |
| `densenet121`, subconjunto sin fuga | A (con fuga potencial), (c) | 86.74 ± 0.21% | 65.72 ± 2.22% | 87.00 ± 0.22% |
| `densenet121`, test completo | B (agrupado por `lesion_id`) | 79.52 ± 0.23% | 62.91 ± 0.56% | 79.54 ± 0.22% |

Brecha paper − `cnn_bilstm` A: **18.0** puntos de accuracy; F1 35.0 puntos (contra Macro-F1) o 16.7 (contra Weighted-F1). `scratch_v1` no replica la receta del paper (`batch_size`, scheduler, fusión ABCD); ver `fase_e_test.md` §4.

## 6. Conclusión

1. Con fuga potencial, A supera a B en test: accuracy +4.2 / +3.3 pts y Macro-F1 +9.2 / +8.7 (`cnn_bilstm` / `densenet121`); los splits son distintos, así que no toda la diferencia es fuga.
2. Dentro del test A el efecto no es uniforme: con lesión en train suben la sensibilidad MEL (+15.5 / +18.3 pts) y la balanced accuracy (+6.1 / +8.4), pero baja la accuracy (-16.2 / -10.9) por tener menos `nv` y peor recall de `nv`.
3. Aun con fuga, `cnn_bilstm` queda en 76.8% de accuracy y 58.4% de Macro-F1, 18.0 y 35.0 pts por debajo del paper (94.82% / 93.35%).
4. La partición por imagen explica una parte de la brecha con el paper, no toda; con estos experimentos no se puede atribuir el resto.
5. La cifra válida de la tesis sigue siendo la del Protocolo B.

## Artefactos

Copias versionadas en [`protocolo_A/`](protocolo_A/): `TEST_DONE.json`, `VAL_REPREDICT_CHECK.json`, `leak_breakdown.json`, `test_image_ids.json`. Los `.npy` y `.keras` quedan en `training/experiments/suite_paper_A_v1/` (ignorados por git; respaldo de entrenamiento en la rama `resultados-paper-a`).

## Historial de cambios
- **2026-11-03:** Cierre del Protocolo A (Adenda v5.0): verificación de val, evaluación única de test, desglose por fuga. Generado con `training/scripts/eval_paper_a.py --report-only`.
