"""
Carga de datos para entrenamiento.

Soporta dos modos de carga:
  1. "preprocessing" — Usa los módulos de preprocessing/src/ para vincular
     metadata, deduplicar y particionar. Requiere que preprocessing/ esté
     disponible en el proyecto.
  2. "class_folders" — Lee directamente de carpetas organizadas por clase
     (akiec/, bcc/, bkl/, df/, mel/, nv/, vasc/). No requiere preprocessing/.
     Usa train_test_split de sklearn para particionar.
  3. "auto" (default) — Detecta automáticamente: si data_dir tiene
     subdirectorios con nombres de clase, usa class_folders; si no, intenta
     preprocessing.

Contrato con preprocessing (ARQUITECTURA.md §3.4):
- Las imágenes llegan como PNG uint8 [0,255]
- La normalización de backbone se aplica aquí, on-the-fly, NO en disco
- Cada backbone recibe exactamente su preprocess_input correspondiente

Augmentación online (v2, 2026-09-24):
- Además de las imágenes aumentadas offline (generadas por preprocessing),
  se aplica augmentación on-the-fly en el pipeline de train_ds.
- Esto genera variaciones aleatorias en CADA época, no solo las 3 variantes
  fijas que estaban en disco, mejorando significativamente la regularización.
- Se usa tf.image nativo (sin Albumentations) para compatibilidad completa
  con el pipeline tf.data sin dependencias adicionales.
"""

import os
import sys
import logging
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

logger = logging.getLogger('training')

# Clases conocidas del dataset HAM10000
KNOWN_CLASSES = {'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'}


class DatasetLoader:
    """
    Construye tf.data.Datasets para train, val y test.

    Soporta dos modos de carga de datos:
    - "preprocessing": usa los módulos de preprocessing/src/
    - "class_folders": lee directamente de carpetas por clase

    Uso:
        loader = DatasetLoader(config, preprocess_fn)
        train_ds, val_ds, test_ds = loader.build()
        label_map = loader.label_map
        mel_index = loader.mel_class_index
    """

    def __init__(self, config: dict, preprocess_fn: Callable):
        """
        Args:
            config: Diccionario completo de training_config.yaml.
            preprocess_fn: Función de preprocesamiento del backbone
                           (ej. tf.keras.applications.resnet50.preprocess_input).
        """
        self.config = config
        self.preprocess_fn = preprocess_fn
        self.input_shape = tuple(config.get('input_shape', [224, 224, 3]))

        # Rutas de datos (soportan variables de entorno como override)
        self.data_dir = Path(
            os.environ.get('DATA_DIR', config.get('data_dir', ''))
        ).resolve()
        self.augmented_dir = Path(
            os.environ.get('AUGMENTED_DIR', config.get('augmented_dir', ''))
        ).resolve()
        self.metadata_csv = Path(
            os.environ.get('METADATA_CSV', config.get('metadata_csv', ''))
        ).resolve()
        self.use_augmented = config.get('use_augmented', False)

        # Modo de carga
        self.data_mode = config.get('data_mode', 'auto')

        # Split config
        split_conf = config.get('split', {})
        self.train_size = split_conf.get('train_size', 0.7)
        self.val_size = split_conf.get('val_size', 0.15)

        # Se construyen durante build()
        self.label_map = {}
        self.mel_class_index = None
        self._train_labels = None  # Para class_weights

    def build(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        """
        Construye los tres datasets.

        Returns:
            (train_ds, val_ds, test_ds) como tf.data.Dataset.
        """
        # Validar existencia del directorio de datos
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"No se encontró el directorio de datos: {self.data_dir}\n"
                f"Coloca el dataset en esa ruta o ajusta 'data_dir' en "
                f"config/training_config.yaml.\n"
                f"También puedes usar la variable de entorno DATA_DIR."
            )

        batch_size = self.config.get('batch_size', 16)

        # Resolver modo de carga
        mode = self._resolve_data_mode()
        logger.info(f"Modo de carga de datos: {mode}")

        if mode == 'class_folders':
            train_df, val_df, test_df = self._load_class_folders()
        else:
            train_df, val_df, test_df = self._load_preprocessing()

        # Guardar labels de train para class_weights
        self._train_labels = train_df['label_idx'].values

        # Construir tf.data.Dataset
        train_ds = self._build_dataset(train_df, batch_size, shuffle=True, augment=True)
        val_ds = self._build_dataset(val_df, batch_size, shuffle=False, augment=False)
        test_ds = self._build_dataset(test_df, batch_size, shuffle=False, augment=False)

        return train_ds, val_ds, test_ds

    def get_train_labels(self) -> np.ndarray:
        """
        Retorna las etiquetas numéricas del set de train.
        Útil para calcular class_weights.

        Debe llamarse después de build().
        """
        if self._train_labels is None:
            raise RuntimeError("Llamar a build() antes de get_train_labels().")
        return self._train_labels

    def get_n_classes(self) -> int:
        """Retorna el número de clases descubierto de la metadata."""
        return len(self.label_map)

    # ── Modos de carga ─────────────────────────────────────────────────

    def _resolve_data_mode(self) -> str:
        """
        Resuelve el modo de carga: 'class_folders' o 'preprocessing'.

        En modo 'auto', detecta si data_dir tiene subdirectorios con
        nombres de clases conocidas.
        """
        if self.data_mode in ('class_folders', 'preprocessing'):
            return self.data_mode

        # Auto-detección: buscar subdirectorios con nombres de clase
        subdirs = {d.name for d in self.data_dir.iterdir() if d.is_dir()}
        if subdirs & KNOWN_CLASSES:
            logger.info(
                f"Auto-detectado: carpetas por clase encontradas en {self.data_dir}"
            )
            return 'class_folders'

        # Verificar si hay archivos directamente (modo preprocessing)
        has_images = any(self.data_dir.glob('*.png'))
        if has_images:
            return 'preprocessing'

        # Default: intentar class_folders si hay subcarpetas
        if subdirs:
            return 'class_folders'

        raise FileNotFoundError(
            f"No se encontraron imágenes ni carpetas de clase en {self.data_dir}.\n"
            f"Estructura esperada:\n"
            f"  Modo class_folders: {self.data_dir}/akiec/, bcc/, bkl/, df/, mel/, nv/, vasc/\n"
            f"  Modo preprocessing: {self.data_dir}/*.png + metadata CSV"
        )

    def _load_class_folders(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Carga datos desde carpetas organizadas por clase.

        Estructura esperada:
            data_dir/
            ├── akiec/  *.png
            ├── bcc/    *.png
            ├── ...
            └── vasc/   *.png

        Usa train_test_split de sklearn (mismo enfoque que notebooks Colab v2).
        """
        from sklearn.model_selection import train_test_split

        seed = self.config.get('seed', 42)
        records = []

        for cls_dir in sorted(self.data_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for img in cls_dir.glob('*.png'):
                records.append({
                    'path': str(img),
                    'label': cls_dir.name,
                    'id': img.stem
                })

        # Fallback: si no hay subdirectorios pero hay metadata CSV
        if not records and self.metadata_csv.exists():
            meta = pd.read_csv(self.metadata_csv)
            id2cls = dict(zip(meta['image_id'], meta['dx']))
            for img in sorted(self.data_dir.rglob('*.png')):
                if img.stem in id2cls:
                    records.append({
                        'path': str(img),
                        'label': id2cls[img.stem],
                        'id': img.stem
                    })

        if not records:
            raise FileNotFoundError(
                f"No se encontraron imágenes en {self.data_dir}.\n"
                f"Coloca las imágenes organizadas por clase:\n"
                f"  {self.data_dir}/akiec/*.png\n"
                f"  {self.data_dir}/bcc/*.png\n"
                f"  ... etc."
            )

        df = pd.DataFrame(records)
        logger.info(f"Imágenes encontradas: {len(df)}")
        logger.info(f"Distribución por clase:\n{df['label'].value_counts().to_string()}")

        # Construir label_map estable
        unique = sorted(df['label'].unique())
        self.label_map = {lbl: i for i, lbl in enumerate(unique)}
        self.mel_class_index = self.label_map.get('mel')
        df['label_idx'] = df['label'].map(self.label_map)

        # Split estratificado
        test_size = 1.0 - self.train_size - self.val_size
        train_val, test_df = train_test_split(
            df, test_size=test_size, stratify=df['label'], random_state=seed
        )
        val_ratio = self.val_size / (self.train_size + self.val_size)
        train_df, val_df = train_test_split(
            train_val, test_size=val_ratio, stratify=train_val['label'], random_state=seed
        )

        logger.info(f"Split → train:{len(train_df)} | val:{len(val_df)} | test:{len(test_df)}")

        # Incorporar imágenes aumentadas al train
        if self.use_augmented and self.augmented_dir.is_dir():
            aug_recs = self._scan_augmented_class_folders(train_df)
            if aug_recs:
                train_df = pd.concat(
                    [train_df, pd.DataFrame(aug_recs)], ignore_index=True
                )
                logger.info(
                    f"Aumentadas offline: {len(aug_recs)} → train total: {len(train_df)}"
                )

        return train_df, val_df, test_df

    def _load_preprocessing(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Carga datos usando los módulos de preprocessing/.

        Requiere que preprocessing/src/ esté disponible en el proyecto.
        """
        # Agregar preprocessing/src al path para importar
        _PREPROCESSING_ROOT = Path(__file__).resolve().parent.parent.parent.parent / 'preprocessing'
        if not _PREPROCESSING_ROOT.exists():
            raise FileNotFoundError(
                f"No se encontró el módulo preprocessing en {_PREPROCESSING_ROOT}.\n"
                f"Para usar data_mode='preprocessing', el directorio preprocessing/ "
                f"debe existir en la raíz del proyecto.\n"
                f"Alternativa: usa data_mode='class_folders' con datos organizados por clase."
            )

        sys.path.insert(0, str(_PREPROCESSING_ROOT))

        from src.curation.adapters.ham10000_adapter import HAM10000Adapter
        from src.curation.metadata_linker import MetadataLinker
        from src.curation.deduplication import Deduplicator
        from src.curation.split_generator import SplitGenerator
        from src.ingestion.batch_loader import BatchLoader

        # Escanear imágenes procesadas
        loader = BatchLoader(self.data_dir)
        references = loader.scan()

        if not references:
            raise FileNotFoundError(
                f"No se encontraron imágenes en {self.data_dir}. "
                f"¿Ejecutaste run_preprocessing.py primero?"
            )

        # Cargar metadata y vincular
        adapter = HAM10000Adapter(self.metadata_csv)
        raw_meta = adapter.load_metadata()
        common_meta = adapter.to_common_schema(raw_meta)

        linked = MetadataLinker.link(references, common_meta)
        linked = Deduplicator.remove_duplicates(linked)

        # Construir label_map
        unique_labels = sorted(linked['label'].unique())
        self.label_map = {label: idx for idx, label in enumerate(unique_labels)}
        self.mel_class_index = self.label_map.get('mel', None)
        linked['label_idx'] = linked['label'].map(self.label_map)

        # Particionar
        train_df, val_df, test_df = SplitGenerator.split(
            linked,
            train_size=self.train_size,
            val_size=self.val_size
        )

        # Incorporar imágenes aumentadas al train
        if self.use_augmented and self.augmented_dir.is_dir():
            aug_refs = self._scan_augmented_preprocessing(train_df)
            if aug_refs:
                aug_df = pd.DataFrame(aug_refs)
                train_df = pd.concat([train_df, aug_df], ignore_index=True)

        return train_df, val_df, test_df

    # ── Escaneo de augmentadas ─────────────────────────────────────────

    def _scan_augmented_class_folders(self, train_df: pd.DataFrame) -> list:
        """
        Escanea imágenes aumentadas cuando están organizadas por clase
        o en carpeta plana con convención _aug_NNN.

        Soporta ambas estructuras:
          augmented_dir/akiec/*.png (por clase)
          augmented_dir/*.png (plano, con nombres tipo ISIC_XXX_aug_NNN.png)
        """
        train_ids = set(train_df['id'])
        id2lbl = dict(zip(train_df['id'], train_df['label']))
        id2idx = dict(zip(train_df['id'], train_df['label_idx']))
        aug_recs = []

        # Verificar si hay subdirectorios (estructura por clase)
        subdirs = [d for d in self.augmented_dir.iterdir() if d.is_dir()]
        if subdirs:
            # Estructura por clase: augmented_dir/akiec/, bcc/, ...
            for cls_dir in sorted(subdirs):
                for img in cls_dir.glob('*.png'):
                    stem = img.stem
                    if '_aug_' in stem:
                        orig = stem.rsplit('_aug_', 1)[0]
                        if orig in train_ids:
                            aug_recs.append({
                                'path': str(img),
                                'label': cls_dir.name,
                                'label_idx': self.label_map.get(cls_dir.name, 0),
                                'id': stem
                            })
        else:
            # Estructura plana: augmented_dir/*.png
            for img in sorted(self.augmented_dir.glob('*.png')):
                stem = img.stem
                if '_aug_' in stem:
                    orig = stem.rsplit('_aug_', 1)[0]
                    if orig in train_ids:
                        aug_recs.append({
                            'path': str(img),
                            'label': id2lbl[orig],
                            'label_idx': id2idx[orig],
                            'id': stem
                        })

        return aug_recs

    def _scan_augmented_preprocessing(self, train_df: pd.DataFrame) -> list:
        """
        Escanea imágenes aumentadas usando la convención del módulo
        preprocessing: ISIC_XXXXXXX_aug_NNN.png en carpeta plana.
        """
        valid_ext = {'.jpg', '.jpeg', '.png'}
        aug_refs = []

        train_label_map = dict(zip(train_df['id'], train_df['label_idx']))
        train_labels_str = dict(zip(train_df['id'], train_df['label']))

        for f in self.augmented_dir.iterdir():
            if not f.is_file() or f.suffix.lower() not in valid_ext:
                continue

            stem = f.stem
            if '_aug_' in stem:
                original_id = stem.rsplit('_aug_', 1)[0]
            else:
                continue

            if original_id in train_label_map:
                aug_refs.append({
                    'id': stem,
                    'path': str(f),
                    'image_id': stem,
                    'label': train_labels_str[original_id],
                    'label_idx': train_label_map[original_id],
                    'group_id': '',
                    'source': 'augmented'
                })

        return aug_refs

    # ── Construcción de tf.data.Dataset ─────────────────────────────────

    def _build_dataset(
        self, df: pd.DataFrame, batch_size: int, shuffle: bool, augment: bool = False
    ) -> tf.data.Dataset:
        """
        Construye un tf.data.Dataset a partir de un DataFrame.

        Pipeline:
        path → leer PNG → decodificar → cast float32 → preprocess_input
             → [augment_online si train] → batch
        """
        paths = df['path'].values
        labels = df['label_idx'].values.astype(np.int32)

        ds = tf.data.Dataset.from_tensor_slices((paths, labels))

        if shuffle:
            ds = ds.shuffle(buffer_size=len(paths), seed=self.config.get('seed', 42))

        ds = ds.map(self._parse_image, num_parallel_calls=tf.data.AUTOTUNE)

        # Augmentación online: solo para el set de entrenamiento.
        # Genera variaciones aleatorias en cada época, complementando
        # la augmentación offline (imágenes _aug_NNN en disco).
        if augment:
            ds = ds.map(self._augment_online, num_parallel_calls=tf.data.AUTOTUNE)

        ds = ds.batch(batch_size)
        ds = ds.prefetch(tf.data.AUTOTUNE)

        return ds

    def _parse_image(self, path: tf.Tensor, label: tf.Tensor):
        """
        Lee y preprocesa una imagen individual.

        Aplica el preprocess_input específico del backbone on-the-fly,
        cerrando el contrato con preprocessing/ARQUITECTURA.md §3.4.
        """
        # Leer el archivo PNG
        raw = tf.io.read_file(path)
        image = tf.io.decode_png(raw, channels=3)

        # Resize como seguro (las imágenes ya deberían ser 224×224)
        image = tf.image.resize(image, [self.input_shape[0], self.input_shape[1]])

        # Cast a float32 para preprocess_input
        image = tf.cast(image, tf.float32)

        # Aplicar normalización específica del backbone
        image = self.preprocess_fn(image)

        return image, label

    def _augment_online(self, image: tf.Tensor, label: tf.Tensor):
        """
        Augmentación on-the-fly para el set de entrenamiento.

        Se aplica DESPUÉS del preprocess_input del backbone para operar
        sobre el espacio normalizado. Usa exclusivamente tf.image nativo
        para compatibilidad con el pipeline tf.data sin dependencias
        adicionales (no requiere Albumentations en GPU).

        Transformaciones:
        - Flip horizontal (p=0.5): lesiones no tienen orientación fija
        - Flip vertical (p=0.5): mayor variación de perspectiva
        - Rotación 90° aleatoria (p~0.75): invariancia a orientación cardinal
        - Brillo ±0.15 (p=0.5): variaciones de iluminación del dermatoscopio
        - Contraste ±0.15 (p=0.5): bordes de distinta prominencia
        - Recorte aleatorio y resize (p~0.5): simula zoom del dermatoscopio

        NOTA: Los parámetros son conservadores para no distorsionar
        semántica clínica (no se cambia hue ni se aplican shears grandes).
        """
        # ── Flips ──────────────────────────────────────────────────────
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)

        # ── Rotación 90° aleatoria ────────────────────────────────────
        k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
        image = tf.image.rot90(image, k=k)

        # ── Jitter fotométrico ─────────────────────────────────────────
        image = tf.image.random_brightness(image, max_delta=0.15)
        image = tf.image.random_contrast(image, lower=0.85, upper=1.15)

        # ── Zoom aleatorio (recorte + resize) ──────────────────────────
        # Simula zoom del dermatoscopio: recorta un área entre 80% y 100%
        # del tamaño original y la redimensiona al tamaño de entrada.
        h, w = self.input_shape[0], self.input_shape[1]
        crop_fraction = tf.random.uniform(shape=[], minval=0.80, maxval=1.0)
        crop_h = tf.cast(tf.cast(h, tf.float32) * crop_fraction, tf.int32)
        crop_w = tf.cast(tf.cast(w, tf.float32) * crop_fraction, tf.int32)
        image = tf.image.random_crop(image, size=[crop_h, crop_w, self.input_shape[2]])
        image = tf.image.resize(image, [h, w])

        return image, label
