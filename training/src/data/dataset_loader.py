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
CLASS_ORDER = ('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc')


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
        split_conf = config.get('split', {})
        self.split_csv = Path(split_conf.get('csv', '')).resolve() if split_conf.get('csv') else None
        if self.split_csv is None:
            raise ValueError("split.csv is required; generate it with scripts/make_splits.py")
        clinical = config.get('clinical_features', config.get('data', {}).get('clinical_features', {}))
        self.clinical_enabled = bool(clinical.get('enabled', False))
        self.clinical_csv = Path(clinical.get('csv', '')).resolve() if clinical.get('csv') else None
        self.clinical_scaler = Path(clinical.get('scaler', '')).resolve() if clinical.get('scaler') else None
        self._clinical = None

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

        batch_size = self.config.get('batch_size', self.config.get('training', {}).get('batch_size', 16))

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
        weight_mode = self.config.get('class_weights', {})
        if isinstance(weight_mode, bool):
            weight_mode = 'balanced_original' if weight_mode else 'none'
        else:
            weight_mode = weight_mode.get('mode', 'balanced_original')
        from .class_weights import weights_vector
        weight_vec = weights_vector(
            train_df['label_idx'].values, len(self.label_map), weight_mode
        )
        sampling = self.config.get("sampling", "none")
        if sampling == "balanced":
            class_datasets = []
            class_counts = []
            for class_index in range(len(self.label_map)):
                class_df = train_df[train_df["label_idx"] == class_index]
                class_counts.append(len(class_df))
                class_datasets.append(
                    self._build_dataset(
                        class_df, batch_size, shuffle=True, augment=True,
                        sample_weights=None,
                    ).repeat()
                )
            probabilities = np.asarray(class_counts, dtype=np.float64) ** 0.5
            probabilities /= probabilities.sum()
            steps = int(np.ceil(len(train_df) / batch_size))
            train_ds = tf.data.Dataset.sample_from_datasets(
                class_datasets,
                weights=probabilities.tolist(),
                seed=self.config.get("seed", 42),
                stop_on_empty_dataset=False,
            ).take(steps)
        else:
            train_ds = self._build_dataset(
                train_df, batch_size, shuffle=True, augment=True,
                sample_weights=weight_vec
            )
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

        Usa exclusivamente el split CSV persistido.
        """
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
        df['image_id'] = df['id']
        logger.info(f"Imágenes encontradas: {len(df)}")
        logger.info(f"Distribución por clase:\n{df['label'].value_counts().to_string()}")

        # Construir label_map estable
        unknown = set(df['label']) - set(CLASS_ORDER)
        if unknown:
            raise ValueError(f"Unknown labels found: {sorted(unknown)}")
        self.label_map = {lbl: i for i, lbl in enumerate(CLASS_ORDER) if lbl in set(df['label'])}
        self.mel_class_index = self.label_map.get('mel')
        df['label_idx'] = df['label'].map(self.label_map)

        # The persisted CSV is the reproducibility contract for both loader modes.
        if self.split_csv:
            from .splits import load_split, validate_split
            split = load_split(self.split_csv)
            validate_split(split, grouped=self.config.get('split', {}).get('protocol') == 'grouped')
            split_map = split.set_index('image_id')['split']
            df['split'] = df['id'].map(split_map)
            if df['split'].isna().any():
                missing = int(df['split'].isna().sum())
                raise ValueError(f"{missing} images are absent from {self.split_csv}")
            self._prepare_clinical_features(df)
            return tuple(
                df[df['split'] == name].drop(columns='split').reset_index(drop=True)
                for name in ('train', 'val', 'test')
            )

        raise ValueError(f"No images from {self.data_dir} matched split CSV {self.split_csv}")

    def _load_preprocessing(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Carga datos usando los módulos de preprocessing/.

        Requiere que preprocessing/src/ esté disponible en el proyecto.
        """
        # Agregar preprocessing/src al path para importar
        _PROJECT_ROOT = Path(__file__).resolve().parents[3]
        _PREPROCESSING_ROOT = _PROJECT_ROOT / 'preprocessing'
        if not _PREPROCESSING_ROOT.exists():
            raise FileNotFoundError(
                f"No se encontró el módulo preprocessing en {_PREPROCESSING_ROOT}.\n"
                f"Para usar data_mode='preprocessing', el directorio preprocessing/ "
                f"debe existir en la raíz del proyecto.\n"
                f"Alternativa: usa data_mode='class_folders' con datos organizados por clase."
            )

        sys.path.insert(0, str(_PROJECT_ROOT))

        from preprocessing.src.curation.adapters.ham10000_adapter import HAM10000Adapter
        from preprocessing.src.curation.metadata_linker import MetadataLinker
        from preprocessing.src.curation.deduplication import Deduplicator
        from preprocessing.src.ingestion.batch_loader import BatchLoader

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
        unknown = set(linked['label']) - set(CLASS_ORDER)
        if unknown:
            raise ValueError(f"Unknown labels found: {sorted(unknown)}")
        self.label_map = {
            label: idx for idx, label in enumerate(CLASS_ORDER)
            if label in set(linked['label'])
        }
        self.mel_class_index = self.label_map.get('mel', None)
        linked['label_idx'] = linked['label'].map(self.label_map)

        from .splits import load_split, validate_split
        split = load_split(self.split_csv)
        validate_split(split, grouped=self.config.get('split', {}).get('protocol') == 'grouped')
        merged = linked.merge(split[['image_id', 'split']], on='image_id', how='inner')
        if merged.empty:
            raise ValueError(f"No processed images matched split CSV {self.split_csv}")
        self._prepare_clinical_features(merged)
        return tuple(
            merged[merged['split'] == name].drop(columns='split').reset_index(drop=True)
            for name in ('train', 'val', 'test')
        )

    def _prepare_clinical_features(self, merged):
        if not self.clinical_enabled:
            return
        if not self.clinical_csv or not self.clinical_csv.exists():
            raise FileNotFoundError(f"ABCD feature CSV not found: {self.clinical_csv}")
        if not self.clinical_scaler or not self.clinical_scaler.exists():
            raise FileNotFoundError(f"ABCD scaler not found: {self.clinical_scaler}")
        from .abcd_scaler import ABCD_COLUMNS, load_scaler
        features = pd.read_csv(self.clinical_csv)
        if features['image_id'].duplicated().any():
            raise ValueError("ABCD feature CSV contains duplicate image_id values.")
        features = features.set_index('image_id')
        missing = set(merged['image_id']) - set(features.index)
        if missing:
            raise ValueError(f"ABCD features missing {len(missing)} images.")
        scaler = load_scaler(self.clinical_scaler)
        values = scaler.transform(features.loc[merged['image_id'], ABCD_COLUMNS])
        self._clinical = dict(zip(merged['image_id'], values.astype(np.float32)))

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
        self, df: pd.DataFrame, batch_size: int, shuffle: bool, augment: bool = False,
        sample_weights: np.ndarray | None = None
    ) -> tf.data.Dataset:
        """
        Construye un tf.data.Dataset a partir de un DataFrame.

        Pipeline:
        path → leer PNG → decodificar → cast float32 → preprocess_input
             → [augment_online si train] → batch
        """
        paths = df['path'].values
        labels = df['label_idx'].values.astype(np.int32)
        clinical = (
            np.asarray([self._clinical[row_id] for row_id in df['image_id']], dtype=np.float32)
            if self.clinical_enabled else None
        )
        weights = sample_weights[labels] if sample_weights is not None else None
        if clinical is not None:
            tensors = ((paths, clinical), labels, weights) if weights is not None else ((paths, clinical), labels)
        else:
            tensors = (paths, labels, weights) if weights is not None else (paths, labels)
        ds = tf.data.Dataset.from_tensor_slices(tensors)

        if clinical is None and weights is None:
            ds = ds.map(self._parse_image, num_parallel_calls=tf.data.AUTOTUNE)
        elif clinical is not None and weights is None:
            ds = ds.map(self._parse_clinical_image, num_parallel_calls=tf.data.AUTOTUNE)
        else:
            ds = ds.map(
                self._parse_clinical_weighted_image if clinical is not None
                else self._parse_weighted_image,
                num_parallel_calls=tf.data.AUTOTUNE
            )
        if self.config.get('cache_in_memory', True):
            ds = ds.cache()
        if shuffle:
            ds = ds.shuffle(
                buffer_size=len(paths), seed=self.config.get('seed', 42),
                reshuffle_each_iteration=True
            )

        # Augmentación online: solo para el set de entrenamiento.
        # Genera variaciones aleatorias en cada época, complementando
        # la augmentación offline (imágenes _aug_NNN en disco).
        if augment:
            ds = ds.map(
                self._augment_clinical_online if clinical is not None
                else self._augment_online,
                num_parallel_calls=tf.data.AUTOTUNE
            )
        if clinical is not None:
            ds = ds.map(
                self._preprocess_clinical_weighted if weights is not None
                else self._preprocess_clinical,
                num_parallel_calls=tf.data.AUTOTUNE
            )
        else:
            ds = ds.map(
                self._preprocess_weighted if weights is not None
                else self._preprocess,
                num_parallel_calls=tf.data.AUTOTUNE
            )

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

        return image, label

    def _parse_weighted_image(self, path, label, weight):
        image, label = self._parse_image(path, label)
        return image, label, weight

    def _parse_clinical_image(self, inputs, label):
        path, clinical = inputs
        image, label = self._parse_image(path, label)
        return (image, clinical), label

    def _parse_clinical_weighted_image(self, inputs, label, weight):
        parsed, label = self._parse_clinical_image(inputs, label)
        return parsed, label, weight

    def _preprocess(self, image, label):
        return self.preprocess_fn(image), label

    def _preprocess_weighted(self, image, label, weight):
        return self.preprocess_fn(image), label, weight

    def _preprocess_clinical(self, inputs, label):
        image, clinical = inputs
        return (self.preprocess_fn(image), clinical), label

    def _preprocess_clinical_weighted(self, inputs, label, weight):
        parsed, label = self._preprocess_clinical(inputs, label)
        return parsed, label, weight

    def _augment_clinical_online(self, inputs, label, weight=None):
        image, clinical = inputs
        image = self._augment_image(image)
        output = ((image, clinical), label)
        return (*output, weight) if weight is not None else output

    def _augment_image(self, image):
        image = tf.cast(image, tf.float32)
        image = tf.image.random_flip_left_right(image)
        image = tf.image.random_flip_up_down(image)
        image = tf.image.random_brightness(image, max_delta=0.15 * 255.0)
        image = tf.image.random_contrast(image, lower=0.85, upper=1.15)
        k = tf.random.uniform(shape=[], minval=0, maxval=4, dtype=tf.int32)
        image = tf.image.rot90(image, k=k)
        h, w = self.input_shape[:2]
        fraction = tf.random.uniform([], minval=0.90, maxval=1.0)
        crop_h = tf.maximum(1, tf.cast(tf.cast(h, tf.float32) * fraction, tf.int32))
        crop_w = tf.maximum(1, tf.cast(tf.cast(w, tf.float32) * fraction, tf.int32))
        image = tf.image.random_crop(image, [crop_h, crop_w, self.input_shape[2]])
        image = tf.image.resize(image, [h, w])
        return image

    def _augment_online(self, image: tf.Tensor, label: tf.Tensor, weight=None):
        """
        Augmentación on-the-fly para el set de entrenamiento.

        Se aplica antes del preprocess_input del backbone sobre [0,255].
        Usa exclusivamente tf.image nativo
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
        image = self._augment_image(image)

        return (image, label, weight) if weight is not None else (image, label)
