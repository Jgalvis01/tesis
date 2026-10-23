# REPORTE — Diagnóstico E1_B (Adenda v1.3)

Todas las decisiones de este reporte usan validation. No se evaluó test después de la adenda.

## D7 — Qué evaluó realmente la corrida histórica

`evaluate.py` usa `argmax` puro por defecto; TTA y threshold MEL solo se activan con flags.
`train.py`, en su flujo de entrenamiento, sí llamaba a `evaluate_model` con el umbral MEL habilitado, optimizado sobre validation.
La evaluación histórica guardó `mel_threshold.threshold=0.17`, por lo que sus métricas de test no son comparables con argmax puro.
No se observó que Fase 1 reprodujera acc=0.5947/MEL=0.8365 en validation.

| Checkpoint | Ruta | Accuracy | Balanced acc | Macro-F1 | MEL recall | Macro AUC | MEL AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| phase1 | `/home/invitado/Escritorio/tesisGalvis/tesis/training/experiments/densenet121_20261022_170402_phase1/best_model.keras` | 0.674354 | 0.582575 | 0.536969 | 0.578616 | 0.915347 | 0.826485 |
| phase2 | `/home/invitado/Escritorio/tesisGalvis/tesis/training/experiments/densenet121_20261022_170402_phase2/best_model.keras` | 0.705800 | 0.707160 | 0.618644 | 0.490566 | 0.938531 | 0.839895 |

Corrección aplicada: las evaluaciones futuras registran `checkpoint_path`, `mel_threshold`, `tta` y `prior_alpha` en `summary.json`; el flujo sin flags usa argmax puro.

## D8 — Sobreajuste controlado

- Accuracy final en 256 imágenes: **1.000000**.
- Loss final: **0.00004829**.
- Gradientes medios: `{"first_conv": 0.07336314022541046, "middle_conv": 0.0035869446583092213, "last_conv": 0.0018712691962718964}`.
- Resultado: **pasa** accuracy >= 0.98 y las tres medias de gradiente > 1e-8.

Conclusión: no hay un bug de trainability, compilación, mixed precision o grafo que bloquee el fine-tuning.

## D9 — Curvas

- Mejor época Fase 1 (índice 0-based): `5`.
- Mejor época Fase 2 (índice 0-based): `26`.
- En la corrida histórica, la pérdida de train seguía bajando cuando ReduceLROnPlateau redujo el LR; el monitor era ruidoso.

| Corrida | Última acc | Última bal acc | Último Macro-F1 | Último MEL | Mejor acc | Mejor bal acc | Mejor Macro-F1 | Mejor MEL | Std Macro-F1 últimas 10 | Épocas |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| r1 | 0.772886 | 0.697591 | 0.677097 | 0.528302 | 0.777778 | 0.697423 | 0.680687 | 0.584906 | 0.006135 | 40 |
| r2 | 0.816212 | 0.669560 | 0.676298 | 0.477987 | 0.814116 | 0.719927 | 0.698194 | 0.477987 | 0.013578 | 40 |
| r3 | 0.806429 | 0.686875 | 0.685353 | 0.471698 | 0.812718 | 0.728086 | 0.705184 | 0.402516 | 0.007258 | 38 |
| r4 | 0.809224 | 0.675614 | 0.685864 | 0.540881 | 0.797345 | 0.716261 | 0.696223 | 0.477987 | 0.011400 | 34 |
| r5a | 0.800839 | 0.687181 | 0.682232 | 0.484277 | 0.809923 | 0.693796 | 0.689897 | 0.503145 | 0.006593 | 40 |
| r5b | 0.805031 | 0.663639 | 0.670676 | 0.471698 | 0.810622 | 0.694341 | 0.704110 | 0.528302 | 0.008957 | 40 |
| r6 | 0.676450 | 0.335745 | 0.287286 | 0.578616 | 0.694619 | 0.301905 | 0.292453 | 0.320755 | 0.005521 | 40 |

## Corridas y decisión

- r1: cosine_warmup, `lr_peak=5e-5`, configuración de pesos original.
- r2: r1 + `sqrt_balanced`.
- r3: r2 + batch 64 y LR de Fase 1 `3e-4`.
- r4: r3 + BatchNorm entrenable.
- r5a/r5b: mejor configuración disponible con `lr_peak=2e-5`/`1e-4`.
- r6: muestreo balanceado con CE sin pesos.

Ninguna corrida alcanzó simultáneamente accuracy >= 0.80, Macro-F1 >= 0.65, balanced accuracy >= 0.65 y MEL recall >= 0.65 en validation.
Por la regla de la adenda, se detiene la búsqueda. No existe configuración final que autorice una evaluación única sobre test.

## Conclusión

El resultado dominante es subajuste combinado con ruido de ponderación y choque de optimización al descongelar. D8 demuestra que el backbone sí puede sobreajustar un subconjunto, pero las corridas completas no generalizan al gate.
