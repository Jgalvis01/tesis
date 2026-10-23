# Guía completa del flujo de entrenamiento

Esta guía describe el procedimiento oficial para entrenar, evaluar y exportar los modelos del proyecto HAM10000.

El flujo está diseñado para:

- mantener splits reproducibles;
- evitar fuga de información entre lesiones;
- entrenar únicamente con imágenes originales;
- seleccionar checkpoints mediante `val_macro_f1`;
- medir sensibilidad de melanoma;
- comparar el protocolo agrupado B con el protocolo aleatorio A;
- dejar evidencia reproducible de cada experimento.

> **Importante:** el protocolo B, agrupado por `lesion_id`, es el resultado defendible para la tesis. El protocolo A solo se utiliza para comparar con el paper.

---

## 1. Requisitos previos

### 1.1 Estructura esperada

Ejecutar los comandos desde la raíz del repositorio:

```text
tesis/
├── preprocessing/
│   ├── data/raw/ham10000/HAM10000_metadata.csv
│   └── data/processed/ham10000/
├── training/
│   ├── config/training_config.yaml
│   ├── train.py
│   ├── evaluate.py
│   └── export.py
└── ...
```

La metadata debe contener como mínimo:

```text
image_id, lesion_id, dx
```

Las imágenes procesadas deben conservar el mismo `image_id` que la metadata.

### 1.2 Entorno virtual en Windows

Desde la raíz del proyecto:

```powershell
python -m venv training\venv
training\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Instalar dependencias:

```powershell
pip install -r training\requirements.txt
pip install -r preprocessing\requirements.txt
```

Para GPU NVIDIA en Linux/WSL2, instalar TensorFlow con soporte CUDA según la versión disponible:

```powershell
pip install "tensorflow[and-cuda]>=2.15.0"
```

En Windows nativo, TensorFlow no ofrece soporte CUDA oficial desde TF 2.11. Se recomienda utilizar WSL2.

### 1.3 Verificar el entorno

```powershell
cd training
python scripts\check_env.py
cd ..
```

Antes de continuar, confirmar:

- TensorFlow importable;
- versión de Python compatible;
- GPU detectada si se entrenará con GPU;
- memoria suficiente;
- directorio de imágenes existente;
- metadata encontrada.

---

## 2. Configuración principal

El archivo de configuración oficial es:

[`config/training_config.yaml`](config/training_config.yaml)

La configuración base utiliza:

```yaml
architecture: "densenet121"
data_mode: "auto"
use_augmented: false
cache_in_memory: true
batch_size: 32
seed: 42
```

El orden de clases es fijo:

```text
akiec, bcc, bkl, df, mel, nv, vasc
```

Por tanto:

```text
MEL_IDX = 4
```

No cambiar este orden entre experimentos.

### 2.2 Preflight obligatorio

Antes de lanzar cualquier experimento, ejecutar:

```powershell
python training\scripts\preflight.py --experiment E1_B
```

El script valida el protocolo y CSV esperados, columnas y conteos del split,
`use_augmented: false`, existencia de los artefactos ABCD cuando están
habilitados, ejecuta las pruebas de `training/tests/` y muestra el
`split_hash`. Debe terminar con exit code 0. Para una prueba rápida puede
usarse `--skip-tests`, pero no para una corrida que se reportará.

Experimentos reconocidos: `E1_B`, `E2_B`, `E3_B`, `E4_B`,
`E7_A_sin_abcd` y `E7_A_con_abcd`.

### 2.1 Rutas

Por defecto, las rutas se interpretan relativas a `training/`:

```yaml
data_dir: "../preprocessing/data/processed/ham10000"
metadata_csv: "../preprocessing/data/raw/ham10000/HAM10000_metadata.csv"
```

Se pueden sobrescribir con:

```powershell
$env:DATA_DIR = "C:\ruta\data\processed\ham10000"
$env:METADATA_CSV = "C:\ruta\HAM10000_metadata.csv"
```

---

## 3. Generar los splits reproducibles

No iniciar ningún entrenamiento antes de generar los CSV de split.

### 3.1 Protocolo B: agrupado por lesión

Este es el protocolo principal de la tesis. Todas las imágenes de una misma lesión deben permanecer en el mismo conjunto.

Antes de generar el split, revisar la columna `lesion_id`. Si contiene valores
vacíos, no se deben descartar esas imágenes: asignar a cada una un identificador
sintético único con el formato `g_<image_id>` **en la misma columna
`lesion_id`**. En HAM10000 se espera que no haya
lesiones huérfanas; si las hay, registrar su cantidad en la bitácora del
experimento. Una lesión tampoco debe tener etiquetas `dx` contradictorias; ese
caso debe resolverse en la metadata antes de entrenar.

Desde la raíz:

```powershell
python training\scripts\make_splits.py `
  preprocessing\data\raw\ham10000\HAM10000_metadata.csv `
  --protocol grouped `
  --seed 42
```

Salida:

```text
training/splits/ham10000_grouped_seed42.csv
```

### 3.2 Protocolo A: aleatorio por imagen

Este protocolo reproduce el esquema comparable con el paper:

```powershell
python training\scripts\make_splits.py `
  preprocessing\data\raw\ham10000\HAM10000_metadata.csv `
  --protocol random `
  --seed 42
```

Salida:

```text
training/splits/ham10000_random_seed42.csv
```

### 3.3 Verificaciones del split

El CSV debe contener:

```text
image_id, lesion_id, dx, split
```

Para el protocolo B, comprobar que no haya intersección de `lesion_id` entre:

```text
train ∩ val = ∅
train ∩ test = ∅
val ∩ test = ∅
```

El `DatasetLoader` valida estas condiciones al construir los datasets.

Comprobar también que la configuración apunta al CSV canónico recién generado:

```powershell
python -c "import yaml; from pathlib import Path; c=yaml.safe_load(Path('training/config/training_config.yaml').read_text()); print(c['split']['csv']); assert 'grouped_seed42' in c['split']['csv']"
```

Si el loader, la configuración y el CSV no corresponden al mismo protocolo,
no iniciar el entrenamiento.

---

## 4. Ejecutar las pruebas CPU

Las pruebas deben ejecutarse antes de lanzar entrenamientos largos:

```powershell
python -m pytest training\tests preprocessing\tests -q
```

Si faltan dependencias, instalar:

```powershell
pip install -r training\requirements.txt
pip install -r preprocessing\requirements.txt
```

No iniciar E1–E7 si las pruebas fallan por errores de código. Los errores de instalación deben resolverse primero.

---

## 5. Preparar el dataset

El entrenamiento utiliza:

- imágenes de `data/processed/`;
- `use_augmented: false`;
- augmentación online solo en train;
- validación y test sin augmentación;
- pesos por clase calculados sobre las imágenes originales de train.

No se debe copiar ni añadir manualmente el contenido de `data/augmented/` al dataset de entrenamiento.

El loader soporta:

### Carpetas por clase

```text
data_dir/
├── akiec/
├── bcc/
├── bkl/
├── df/
├── mel/
├── nv/
└── vasc/
```

### Directorio plano con metadata

```text
data_dir/
├── ISIC_0000000.png
├── ISIC_0000001.png
└── ...
```

En ambos casos se utiliza el mismo CSV persistido de split.

Antes de iniciar E1, comprobar los conteos directamente contra el CSV canónico:

```powershell
python -c "import pandas as pd; p=r'training\splits\ham10000_grouped_seed42.csv'; d=pd.read_csv(p); print(d.groupby('split').size().to_dict()); assert set(d['split']) == {'train','val','test'}"
```

La salida debe coincidir con los conteos registrados en el experimento. No
continuar si el modo de carga encuentra imágenes fuera del split o si
`training_config.yaml` apunta a otro protocolo.

---

## 6. Entrenamiento E1_B: baseline oficial

E1_B utiliza DenseNet121 con el protocolo agrupado.

Desde `training/`:

```powershell
cd training
python train.py --architecture densenet121 --protocol grouped
```

El entrenamiento ejecuta:

1. fijación de semillas;
2. configuración de GPU;
3. carga del split agrupado;
4. cálculo de pesos de clase;
5. construcción del modelo;
6. fase 1 con backbone congelado;
7. fase 2 con fine-tuning;
8. evaluación sobre test;
9. guardado de logs y checkpoints.

Nota: el experimento histórico `densenet121_phase1_phase2`, con accuracy 0.850
y sensibilidad MEL 0.581, fue ejecutado bajo el protocolo A. No es el baseline
válido para generalización por lesión. E1_B produce el primer número válido bajo
el protocolo principal de la tesis.

### 6.1 Fase 1

Configuración base:

```text
learning rate: 1e-3
máximo: 15 épocas
early stopping: patience 5
```

Solo se entrena la cabeza clasificadora.

### 6.2 Fase 2

Configuración base:

```text
learning rate: 1e-4
máximo: 60 épocas
early stopping: patience 12
ReduceLROnPlateau: factor 0.3, patience 4
```

Se descongela todo el backbone excepto las capas `BatchNormalization` y se recompila el modelo.

### 6.3 Salidas esperadas

```text
training/experiments/
├── densenet121_<timestamp>_phase1/
│   ├── best_model.keras
│   ├── training_log.csv
│   └── tensorboard/
├── densenet121_<timestamp>_phase2/
│   ├── best_model.keras
│   ├── training_log.csv
│   └── tensorboard/
└── densenet121_<timestamp>/
    ├── run_config.json
    ├── summary.json
    └── evaluation_summary.json
```

El checkpoint se selecciona por:

```text
val_macro_f1
```

También se registran:

- `val_bal_acc`;
- `val_mel_recall`;
- accuracy;
- loss;
- segundos por época.

---

## 7. Verificar el gate de E1_B

Después de completar E1_B:

```powershell
python scripts\check_gate.py experiments\<run_id>
```

El gate utiliza estos umbrales de sanidad:

```text
accuracy          >= 0.72
balanced_accuracy >= 0.55
macro_f1          >= 0.55
mel_recall        >= 0.50
```

Estos valores no son la meta final de calidad. Solo detectan errores graves, como colapso total hacia `nv`.

Si el gate falla:

1. no iniciar E2–E7;
2. revisar `summary.json`;
3. revisar distribución de predicciones;
4. revisar matriz de confusión;
5. revisar que el split sea el correcto;
6. revisar que no se esté usando `data/augmented/`;
7. revisar normalización y class weights.

Este gate también debe ejecutarse después de E2_B, E3_B, E4_B y cada variante
de E7_A. Un fallo debe tratarse primero como posible error de configuración o
pipeline, no como una limitación del modelo; revisar el experimento antes de
continuar con el siguiente.

E3_B es independiente de E2_B: si el modelo desde cero falla el gate, E3_B
puede continuar porque usa un backbone preentrenado. Si fallan E1_B, E3_B o
E4_B, no lanzar el siguiente experimento hasta corregir el pipeline, porque
comparten la ruta principal de backbone, augmentación y class weights.
Los experimentos fallidos se conservan en `results_table.csv` con
`gate_passed: false` y una nota de diagnóstico; no se eliminan.

---

## 8. Entrenamiento E2_B: CNN-BiLSTM desde cero

Ejecutar solo después de validar E1_B:

```powershell
python train.py --architecture cnn_bilstm --protocol grouped
```

Características:

- cinco bloques convolucionales;
- 49 tokens espaciales;
- BiLSTM;
- entrenamiento end-to-end desde cero;
- learning rate inicial `1e-3`;
- hasta 100 épocas;
- early stopping con paciencia 20.

Este modelo utiliza:

```text
tf.image.per_image_standardization
```

en lugar de la normalización de ImageNet.

---

## 9. Entrenamiento E3_B: DenseNet121-BiLSTM

Ejecutar:

```powershell
python train.py --architecture densenet121_bilstm --protocol grouped
```

Características:

- DenseNet121 preentrenado;
- mapa espacial convertido en 49 tokens;
- BiLSTM;
- fine-tuning del backbone excepto BatchNormalization;
- sin características ABCD.

Este experimento mide la mejora de conservar la estructura espacial frente al baseline GAP de E1.

Ejecutar el gate de sanidad sobre E3_B antes de preparar ABCD.

---

## 10. Preparar las características ABCD

### 10.1 Extraer features

Desde la raíz:

```powershell
python preprocessing\scripts\run_abcd_extraction.py `
  preprocessing\data\processed\ham10000 `
  training\features\abcd_features.csv
```

El CSV generado contiene:

```text
image_id
asym_major
asym_minor
log_compactness
solidity
std_R
std_G
std_B
entropy_gray
delta_L
diam_rel
area_frac
seg_ok
```

### 10.2 Ajustar el scaler usando solo train

```powershell
python training\scripts\prepare_abcd.py `
  training\features\abcd_features.csv `
  training\splits\ham10000_grouped_seed42.csv `
  training\features\abcd_scaler_seed42.joblib
```

El scaler no debe ajustarse usando validation ni test.

### 10.3 Activar ABCD

Editar `training/config/training_config.yaml`:

```yaml
clinical_features:
  enabled: true
  n_clinical: 12
  csv: "features/abcd_features.csv"
  scaler: "features/abcd_scaler_seed42.joblib"
```

### 10.4 Entrenar E4_B

```powershell
python train.py --architecture densenet121_bilstm --protocol grouped
```

Con ABCD activado, el modelo recibe:

```text
(imagen, vector_abcd)
```

El vector tiene 12 valores normalizados.

Ejecutar el gate de sanidad sobre E4_B y detener el flujo si falla.

---

## 11. Entrenamiento E7_A: comparación con el paper

E7_A se ejecuta en dos variantes:

1. `E7_A_sin_abcd`: misma arquitectura que E3_B, para aislar el efecto del
   protocolo A frente al protocolo B.
2. `E7_A_con_abcd`: arquitectura con ABCD, para la comparación metodológica con
   el paper cuando este declara el uso de ABCDE.

Registrar la variante en `results_table.csv` mediante una columna `abcd`. Si el
tiempo es limitado, la variante prioritaria es `E7_A_con_abcd`.

Para `E7_A_sin_abcd`, desactivar ABCD:

```yaml
clinical_features:
  enabled: false
```

Ejecutar:

```powershell
python train.py --architecture densenet121_bilstm --protocol random
```

Para `E7_A_con_abcd`, la opción recomendada es ajustar un scaler propio sobre
el train del protocolo A:

```powershell
python training\scripts\prepare_abcd.py `
  training\features\abcd_features.csv `
  training\splits\ham10000_random_seed42.csv `
  training\features\abcd_scaler_random_seed42.joblib
```

Luego apuntar `clinical_features.scaler` a ese archivo, activar de nuevo ABCD
y ejecutar el mismo comando. Si se reutiliza el scaler de B, documentarlo en
`docs/training.md` como una limitación metodológica: sus medias y desviaciones
se ajustaron sobre el train agrupado y no coinciden exactamente con el train A.
Ambas variantes deben pasar el gate de sanidad.

Estos resultados deben etiquetarse como:

```text
Protocolo A — comparación con paper
```

No debe presentarse como estimación de generalización real porque puede existir fuga entre imágenes de la misma lesión.

---

## 12. Evaluación independiente

Evaluar un checkpoint:

```powershell
python evaluate.py `
  experiments\<run_id>_phase2\best_model.keras `
  --architecture densenet121
```

Para activar threshold tuning de MEL:

```powershell
python evaluate.py `
  experiments\<run_id>_phase2\best_model.keras `
  --architecture densenet121 `
  --mel-threshold
```

`train.py` calcula el threshold una sola vez usando validation y lo guarda en
`run_config.json`. En esta evaluación, `--mel-threshold` **carga** ese valor y
lo aplica sobre test; no lo recalcula. Si el campo no existe, el comando aborta
para evitar fuga de información. `--recompute-mel-threshold` está reservado
para debug y no debe usarse para reportar resultados.

El reporte debe conservar tanto la sensibilidad MEL con argmax como la
sensibilidad MEL después del threshold. El threshold se ajusta únicamente con
validation, nunca con test.

Para activar TTA:

```powershell
python evaluate.py `
  experiments\<run_id>_phase2\best_model.keras `
  --architecture densenet121 `
  --tta `
  --mel-threshold
```

El threshold de MEL debe ajustarse usando validation. Nunca se debe ajustar usando test.

### 12.1 Archivos de evaluación

```text
summary.json
evaluation_summary.json
classification_report.txt
confusion_matrix.png
confusion_matrix.csv
confusion_matrix_normalized.csv
```

Las métricas principales son:

- accuracy;
- balanced accuracy;
- Macro-F1;
- Weighted-F1;
- macro precision;
- macro recall;
- sensibilidad de MEL;
- especificidad de MEL;
- AUC de MEL;
- AUC macro OvR;
- intervalos de confianza bootstrap.

---

## 13. Reanudar un entrenamiento

Si una corrida se interrumpe:

```powershell
python train.py --resume experiments\<run_id>
```

El sistema intenta detectar si debe:

- continuar fase 2;
- evaluar una corrida ya completada.

Verificar siempre que el `run_id` corresponda al experimento correcto.

---

## 14. Exportar el modelo final

```powershell
python export.py `
  experiments\<run_id>_phase2\best_model.keras `
  --architecture densenet121 `
  --output-dir experiments\<run_id>\deployment
```

La exportación puede generar:

```text
deployment/
├── best_model.keras
├── model.tflite
├── saved_model/
├── model_config.json
├── label_map.json
└── abcd_scaler.joblib   # si el modelo usa ABCD
```

Para CNN-BiLSTM, TFLite no es obligatorio:

```powershell
python export.py `
  experiments\<run_id>_phase2\best_model.keras `
  --architecture cnn_bilstm `
  --no-tflite
```

Antes de usar el artefacto exportado, comprobar que conserva las predicciones
del checkpoint original. Ejecutar desde `training/`:

```powershell
python -c "import numpy as np, tensorflow as tf; a=tf.keras.models.load_model(r'experiments\<run_id>_phase2\best_model.keras'); b=tf.keras.models.load_model(r'experiments\<run_id>\deployment\best_model.keras'); x=np.random.rand(8,224,224,3).astype('float32'); pa=a.predict(x,verbose=0); pb=b.predict(x,verbose=0); assert np.allclose(pa,pb,atol=1e-5); print('OK: diferencia de predicciones <= 1e-5')"
```

Para modelos con entrada clínica, repetir la prueba con una segunda entrada
ABCD de forma `(8, 12)` y con el mismo formato usado durante el entrenamiento.

---

## 15. Comparar experimentos

```powershell
python train.py --compare
```

La comparación histórica se guarda en:

```text
training/experiments/comparison.csv
```

Para la tabla final de tesis, conservar explícitamente estas columnas:

```text
exp_id
model
protocol
seed
accuracy
balanced_accuracy
macro_f1
weighted_f1
mel_sensitivity
mel_specificity
mel_auc
macro_auc
total_params
trainable_params
sec_per_epoch
abcd
```

---

## 16. Orden oficial de experimentos

No lanzar todos los modelos al mismo tiempo. Seguir este orden:

```text
E0  Diagnóstico del modelo anterior
E1  DenseNet121, protocolo B
    ↓ gate de sanidad
E2  CNN-BiLSTM, protocolo B
E3  DenseNet121-BiLSTM, protocolo B
E4  DenseNet121-BiLSTM + ABCD, protocolo B
E7  Mejor arquitectura, protocolo A
E6  Mejor configuración × seeds 42, 43, 44 + TTA
```

E5, con ROI crop, es opcional:

```text
E5  Mejor configuración + ROI crop
```

Solo ejecutar E5 si E1–E4 terminan sin bloquear el cronograma.

E7 debe producir las dos variantes `E7_A_sin_abcd` y `E7_A_con_abcd`
descritas en §11. Si el 5 de noviembre E4 aún no ha terminado, detener E2 o
E5 antes de iniciar más corridas y priorizar E4, E7 y E6. Congelar los
resultados finales el 12 de noviembre.

Si el 10 de noviembre E6 con tres seeds aún no ha terminado, lanzar solo las
seeds 43 y 44. Si el 11 de noviembre todavía no termina, congelar E6 con las
seeds completadas y reportar el número de seeds por restricción de cómputo.
No invadir la semana de redacción con nuevas corridas GPU.

### Presupuesto orientativo de cómputo

| Experimento | Tiempo GPU estimado | Prioridad si falta tiempo |
|---|---:|---|
| E1_B | 3–4 h | No recortar |
| E2_B | 6–8 h | Recortar primero |
| E3_B | 4–5 h | No recortar |
| E4_B | 4–5 h (+1 h de ABCD) | No recortar |
| E7_A | 4–5 h por variante | Ejecutar al menos la variante con ABCD |
| E6 | 12–15 h (3 seeds) | Reducir a 2 seeds |

---

## 17. Criterios de selección

El mejor checkpoint se selecciona por:

1. mayor `val_macro_f1`;
2. en empate, mayor `val_mel_recall`.

El modelo final se selecciona considerando:

1. Macro-F1;
2. balanced accuracy;
3. sensibilidad de MEL;
4. AUC de MEL;
5. estabilidad entre seeds;
6. intervalos de confianza;
7. ausencia de fuga de datos.

Accuracy no debe ser la única métrica debido al predominio de `nv`.

---

## 18. Convenciones para reportar resultados

Siempre indicar:

- arquitectura;
- protocolo A o B;
- seed;
- split usado;
- hash del split;
- uso o no de ABCD;
- uso o no de ROI;
- uso o no de TTA;
- class weights;
- loss;
- cantidad total de parámetros;
- cantidad de parámetros entrenables;
- métricas de validation;
- métricas de test;
- intervalos de confianza.
- `split_hash` tomado de `run_config.json`;
- columna `abcd` explícita, incluyendo `false` cuando no se usan features clínicas.

El resultado principal de la tesis debe ser el protocolo B.

El protocolo A debe presentarse únicamente como comparación con el paper y debe etiquetarse explícitamente.

---

## 19. Solución de problemas frecuentes

### No encuentra el split CSV

Generar los splits desde la raíz:

```powershell
python training\scripts\make_splits.py `
  preprocessing\data\raw\ham10000\HAM10000_metadata.csv `
  --protocol grouped `
  --seed 42
```

### No encuentra imágenes

Revisar:

```yaml
data_dir: "../preprocessing/data/processed/ham10000"
```

Y confirmar que el comando se ejecuta desde `training/`.

### Error de memoria GPU

Reducir batch size:

```powershell
python train.py --architecture densenet121 --batch-size 16
```

### Gate fallido

No continuar automáticamente con E2–E7. Revisar:

- distribución de predicciones;
- clase `nv`;
- `mel_recall`;
- `summary.json`;
- split;
- class weights;
- normalización;
- rutas de imágenes.

### ABCD no encontrado

Confirmar la existencia de:

```text
training/features/abcd_features.csv
training/features/abcd_scaler_seed42.joblib
```

Y que `clinical_features.enabled` esté en `true`.

---

## 20. Definición de flujo terminado

### Estado de la ejecución del 22-oct-2026

El flujo de preparación y el primer entrenamiento ya fueron ejecutados:

- HAM10000 localizado en `archive/` y preparado en `preprocessing/data/raw/ham10000/`.
- 10.015 imágenes procesadas en `preprocessing/data/processed/ham10000/`.
- Splits agrupado y aleatorio generados con seed 42.
- Preflight de E1_B aprobado.
- E1_B finalizado con DenseNet121 y protocolo agrupado.
- Resultado histórico E1_B: accuracy 0.5947, balanced accuracy 0.5742,
  Macro-F1 0.5149 y sensibilidad MEL 0.8365. Se obtuvo con postprocesado MEL
  no completamente registrado, no con argmax puro. La adenda v1.3 ejecutó
  r1–r6 solo en validation y ninguna pasó el gate.
- El gate falló por accuracy y Macro-F1; E2–E7 permanecen bloqueados hasta
  completar el diagnóstico.

Se corrigieron durante la ejecución el conflicto de imports entre los dos
paquetes `src`, el modo de `ReduceLROnPlateau` y la variable no definida del
gate. Los tests de entrenamiento quedaron en 4/4.

La preparación y la primera corrida ya están completadas, pero el flujo
experimental completo todavía no está terminado. En el estado actual:

- las dependencias están instaladas;
- `check_env.py` termina correctamente con GPU;
- existen los CSV de split;
- las pruebas CPU pasan;
- E1_B se ejecutó y guarda sus artefactos;
- el gate de E1_B **no pasa** por accuracy y Macro-F1;
- E2–E7 deben permanecer detenidos hasta diagnosticar E1_B.

El flujo experimental se considerará terminado cuando:

- las dependencias están instaladas;
- `check_env.py` termina correctamente;
- existen los CSV de split;
- las pruebas CPU pasan;
- E1_B se ejecuta;
- el gate de E1_B pasa;
- cada corrida guarda `run_config.json`;
- cada corrida guarda `summary.json`;
- el gate pasa en cada experimento ejecutado;
- se conserva el checkpoint `.keras`;
- la recarga del modelo exportado conserva las predicciones con tolerancia
  absoluta menor o igual a `1e-5`;
- los resultados se reportan con protocolo y seed;
- el test solo se utiliza para la evaluación final de cada configuración.

No se deben comparar métricas de experimentos generados con splits o configuraciones diferentes sin indicarlo explícitamente.
