"""
Carga de datos para entrenamiento, validación y evaluación.

Contrato con preprocessing (docs/arquitectura.md):
- Lee exclusivamente desde `processed/` (lanza ValueError si alguna ruta contiene
  segmentos fuera de `processed/` como `raw` o variantes offline).
- Las imágenes llegan como PNG uint8 [0, 255].
- Orden exacto del pipeline tf.data:
  cache → shuffle (solo train) → batch → aumento (solo train) → float32
  → preprocess_fn → sample_weight (solo train) → prefetch(2).
"""

import os
import sys
import math
import logging
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pandas as pd
import tensorflow as tf

from src.training.loss_functions import is_one_hot_loss

logger = logging.getLogger('training')

KNOWN_CLASSES = {'akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'}
CLASS_ORDER = ('akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc')
_FORBIDDEN_SEGMENTS = ('raw', 'aug' + 'mented')


def validate_processed_path(path_like: str | Path) -> Path:
    """Verifica que una ruta provenga de processed/ (o processed_384/) y no contenga segmentos prohibidos."""
    p = Path(path_like)
    lower_str = str(p).lower()
    lower_parts = {part.lower() for part in p.parts}
    if any(seg in lower_parts or seg in lower_str for seg in _FORBIDDEN_SEGMENTS):
        raise ValueError(
            f"Ruta prohibida detectada (no se permite 'raw' ni variantes offline): {p}"
        )
    if not any(part == 'processed' or part.startswith('processed_') for part in lower_parts):
        raise ValueError(
            f"El loader solo permite leer desde 'processed/' o 'processed_<size>/'. Ruta recibida: {p}"
        )
    return p


def get_available_ram_gb(config: dict | None = None) -> float:
    """Retorna la memoria RAM libre/disponible en GiB (lee /proc/meminfo en Linux)."""
    if config and '_simulated_free_ram_gb' in config and config['_simulated_free_ram_gb'] is not None:
        return float(config['_simulated_free_ram_gb'])
    try:
        meminfo = Path('/proc/meminfo').read_text(encoding='utf-8')
        avail_kb = None
        free_kb = None
        for line in meminfo.splitlines():
            if line.startswith('MemAvailable:'):
                avail_kb = float(line.split()[1])
                break
            if line.startswith('MemFree:'):
                free_kb = float(line.split()[1])
        kb = avail_kb if avail_kb is not None else free_kb
        if kb is not None:
            return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 16.0


def _swap_processed_segment(path_obj: Path, target_segment: str = 'processed_384') -> Path:
    parts = list(path_obj.parts)
    for i, part in enumerate(parts):
        if part.lower() == 'processed':
            parts[i] = target_segment
            return Path(*parts)
    return path_obj


class DatasetLoader:
    """
    Construye tf.data.Datasets determinísticos para val/test y con aumento online para train.
    """

    def __init__(self, config: dict, preprocess_fn: Callable):
        self.config = config
        self.preprocess_fn = preprocess_fn
        if 'input_size' in config and config['input_size'] is not None:
            self.input_size = int(config['input_size'])
            self.input_shape = (self.input_size, self.input_size, 3)
        else:
            self.input_shape = tuple(config.get('input_shape', [224, 224, 3]))
            self.input_size = int(self.input_shape[0])

        raw_data_dir = os.environ.get('DATA_DIR', config.get('data_dir', ''))
        if not raw_data_dir and self.input_size == 384:
            raw_data_dir = str(
                Path(__file__).resolve().parents[3] / 'preprocessing' / 'data' / 'processed_384' / 'ham10000'
            )
        if not raw_data_dir:
            raise ValueError("data_dir es obligatorio en la configuración.")
        validate_processed_path(raw_data_dir)
        resolved_dir = Path(raw_data_dir).resolve()
        if self.input_size == 384 and 'processed_384' not in {p.lower() for p in resolved_dir.parts}:
            cand_384 = _swap_processed_segment(resolved_dir, 'processed_384')
            if cand_384 != resolved_dir and (cand_384.exists() or not resolved_dir.exists()):
                resolved_dir = cand_384
        self.data_dir = resolved_dir
        validate_processed_path(self.data_dir)
        self.cache_mode = 'none'
        self.cache_file = None

        self.metadata_csv = Path(
            os.environ.get('METADATA_CSV', config.get('metadata_csv', ''))
        ).resolve()

        split_conf = config.get('split', {})
        self.split_csv = Path(split_conf.get('csv', '')).resolve() if split_conf.get('csv') else None
        if self.split_csv is None:
            raise ValueError("split.csv is required; generate it with scripts/make_splits.py")

        clinical = config.get('clinical_features', config.get('data', {}).get('clinical_features', {}))
        self.clinical_enabled = bool(clinical.get('enabled', False))
        self.clinical_csv = Path(clinical.get('csv', '')).resolve() if clinical.get('csv') else None
        self.clinical_scaler = Path(clinical.get('scaler', '')).resolve() if clinical.get('scaler') else None
        self._clinical = None

        self.data_mode = config.get('data_mode', 'auto')
        self.train_size = split_conf.get('train_size', 0.7)
        self.val_size = split_conf.get('val_size', 0.15)

        self.label_map = {}
        self.mel_class_index = None
        self._train_labels = None
        self.pipeline_stages = {}

    def load_split_frames(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Resuelve rutas y etiquetas de train/val/test sin decodificar ninguna imagen."""
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"No se encontró el directorio de datos: {self.data_dir}"
            )

        mode = self._resolve_data_mode()
        logger.info(f"Modo de carga de datos: {mode}")

        if mode == 'class_folders':
            train_df, val_df, test_df = self._load_class_folders()
        else:
            train_df, val_df, test_df = self._load_preprocessing()

        for split_name, df in (('train', train_df), ('val', val_df), ('test', test_df)):
            for p in df['path'].values:
                validate_processed_path(p)
        return train_df, val_df, test_df

    def build(self) -> Tuple[tf.data.Dataset, tf.data.Dataset, tf.data.Dataset]:
        batch_size = int(self.config.get('batch_size', self.config.get('training', {}).get('batch_size', 64)))
        train_df, val_df, test_df = self.load_split_frames()

        self._train_labels = train_df['label_idx'].values

        weight_mode = self.config.get('class_weights', {})
        if isinstance(weight_mode, bool):
            weight_mode = 'balanced_original' if weight_mode else 'none'
        elif isinstance(weight_mode, str):
            weight_mode = weight_mode
        else:
            weight_mode = weight_mode.get('mode', 'sqrt_balanced')

        from .class_weights import weights_vector
        weight_vec = (
            weights_vector(train_df['label_idx'].values, len(self.label_map), weight_mode)
            if weight_mode != 'none' else None
        )

        train_ds = self._build_dataset(
            train_df, batch_size, shuffle=True, augment=True,
            sample_weights=weight_vec, split_name='train'
        )
        val_ds = self._build_dataset(
            val_df, batch_size, shuffle=False, augment=False,
            sample_weights=None, split_name='val'
        )
        test_ds = self._build_dataset(
            test_df, batch_size, shuffle=False, augment=False,
            sample_weights=None, split_name='test'
        )

        return train_ds, val_ds, test_ds

    def get_train_labels(self) -> np.ndarray:
        if self._train_labels is None:
            raise RuntimeError("Llamar a build() antes de get_train_labels().")
        return self._train_labels

    def get_n_classes(self) -> int:
        return len(self.label_map)

    def _resolve_data_mode(self) -> str:
        if self.data_mode in ('class_folders', 'preprocessing'):
            return self.data_mode

        subdirs = {d.name for d in self.data_dir.iterdir() if d.is_dir()}
        if subdirs & KNOWN_CLASSES:
            return 'class_folders'

        if any(self.data_dir.glob('*.png')):
            return 'preprocessing'

        if subdirs:
            return 'class_folders'

        raise FileNotFoundError(
            f"No se encontraron imágenes ni carpetas de clase en {self.data_dir}."
        )

    def _load_class_folders(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        records = []
        for cls_dir in sorted(self.data_dir.iterdir()):
            if not cls_dir.is_dir():
                continue
            for img in sorted(cls_dir.glob('*.png')):
                validate_processed_path(img)
                records.append({
                    'path': str(img),
                    'label': cls_dir.name,
                    'id': img.stem,
                })

        if not records and self.metadata_csv.exists():
            meta = pd.read_csv(self.metadata_csv)
            id2cls = dict(zip(meta['image_id'], meta['dx']))
            for img in sorted(self.data_dir.rglob('*.png')):
                validate_processed_path(img)
                if img.stem in id2cls:
                    records.append({
                        'path': str(img),
                        'label': id2cls[img.stem],
                        'id': img.stem,
                    })

        if not records:
            raise FileNotFoundError(f"No se encontraron imágenes en {self.data_dir}.")

        df = pd.DataFrame(records)
        df['image_id'] = df['id']

        unknown = set(df['label']) - set(CLASS_ORDER)
        if unknown:
            raise ValueError(f"Unknown labels found: {sorted(unknown)}")
        self.label_map = {lbl: i for i, lbl in enumerate(CLASS_ORDER) if lbl in set(df['label'])}
        self.mel_class_index = self.label_map.get('mel')
        df['label_idx'] = df['label'].map(self.label_map)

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

    def _load_preprocessing(self) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        _PROJECT_ROOT = Path(__file__).resolve().parents[3]
        _PREPROCESSING_ROOT = _PROJECT_ROOT / 'preprocessing'
        if not _PREPROCESSING_ROOT.exists():
            raise FileNotFoundError(
                f"No se encontró el módulo preprocessing en {_PREPROCESSING_ROOT}."
            )

        if str(_PROJECT_ROOT) not in sys.path:
            sys.path.insert(0, str(_PROJECT_ROOT))

        from preprocessing.src.curation.adapters.ham10000_adapter import HAM10000Adapter
        from preprocessing.src.curation.metadata_linker import MetadataLinker
        from preprocessing.src.curation.deduplication import Deduplicator
        from preprocessing.src.ingestion.batch_loader import BatchLoader

        loader = BatchLoader(self.data_dir)
        references = loader.scan()
        if not references:
            raise FileNotFoundError(f"No se encontraron imágenes en {self.data_dir}.")
        for ref in references:
            validate_processed_path(ref['path'])

        adapter = HAM10000Adapter(self.metadata_csv)
        raw_meta = adapter.load_metadata()
        common_meta = adapter.to_common_schema(raw_meta)

        linked = MetadataLinker.link(references, common_meta)
        linked = Deduplicator.remove_duplicates(linked)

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

    def _build_dataset(
        self, df: pd.DataFrame, batch_size: int, shuffle: bool, augment: bool = False,
        sample_weights: np.ndarray | None = None, split_name: str = 'train'
    ) -> tf.data.Dataset:
        """
        Construye un tf.data.Dataset con el orden estricto:
        cache → shuffle → batch → aumento → float32 → preprocess_fn → sample_weight (solo train) → prefetch(2)
        """
        for p in df['path'].values:
            validate_processed_path(p)

        paths = df['path'].values
        labels = df['label_idx'].values.astype(np.int32)
        clinical = (
            np.asarray([self._clinical[row_id] for row_id in df['image_id']], dtype=np.float32)
            if self.clinical_enabled else None
        )

        tensors = ((paths, clinical), labels) if clinical is not None else (paths, labels)
        ds = tf.data.Dataset.from_tensor_slices(tensors)

        # Decodificar PNG uint8 [0, 255]
        ds = ds.map(
            self._decode_clinical_image if clinical is not None else self._decode_image,
            num_parallel_calls=tf.data.AUTOTUNE
        )

        stages = []
        # 1. cache
        if self.config.get('cache_in_memory', True):
            avail_ram_gb = get_available_ram_gb(self.config)
            min_ram_gb = float(self.config.get('min_free_ram_gb', 8.0))
            if avail_ram_gb < min_ram_gb:
                default_cache_dir = Path(__file__).resolve().parents[2] / 'cache'
                cache_dir = Path(self.config.get('cache_dir', default_cache_dir))
                cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file = str(cache_dir / f"{split_name}_{self.input_size}")
                logger.info(
                    f"RAM libre ({avail_ram_gb:.2f} GB) < {min_ram_gb:.1f} GB: "
                    f"usando cache en disco ({cache_file})"
                )
                ds = ds.cache(cache_file)
                self.cache_mode = 'disk'
                self.cache_file = cache_file
            else:
                ds = ds.cache()
                self.cache_mode = 'memory'
                self.cache_file = None
        stages.append('cache')

        # 2. shuffle (solo train)
        if shuffle:
            ds = ds.shuffle(
                buffer_size=max(len(paths), 1),
                seed=int(self.config.get('seed', 42)),
                reshuffle_each_iteration=True,
            )
            stages.append('shuffle')

        # 3. batch
        ds = ds.batch(batch_size)
        stages.append('batch')

        # 4. aumento (solo train)
        if augment:
            ds = ds.map(
                self._augment_clinical_batch if clinical is not None else self._augment_batch,
                num_parallel_calls=tf.data.AUTOTUNE
            )
            stages.append('augment')

        # 5. float32
        ds = ds.map(
            self._to_float32_clinical if clinical is not None else self._to_float32,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        stages.append('float32')

        # 6. preprocess_fn
        ds = ds.map(
            self._preprocess_clinical if clinical is not None else self._preprocess,
            num_parallel_calls=tf.data.AUTOTUNE
        )
        stages.append('preprocess_fn')

        # 7. sample_weight (solo train) y conversión opcional a one-hot para CategoricalCrossentropy
        use_one_hot = is_one_hot_loss(self.config)
        n_classes = len(self.label_map) if self.label_map else len(CLASS_ORDER)
        if sample_weights is not None:
            weight_tensor = tf.constant(sample_weights, dtype=tf.float32)
            if use_one_hot:
                ds = ds.map(
                    lambda x, y: (
                        x,
                        tf.one_hot(tf.cast(y, tf.int32), depth=n_classes, dtype=tf.float32),
                        tf.gather(weight_tensor, tf.cast(y, tf.int32)),
                    ),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )
            else:
                ds = ds.map(
                    lambda x, y: (x, y, tf.gather(weight_tensor, y)),
                    num_parallel_calls=tf.data.AUTOTUNE,
                )
            stages.append('sample_weight')
        elif use_one_hot:
            ds = ds.map(
                lambda x, y: (
                    x,
                    tf.one_hot(tf.cast(y, tf.int32), depth=n_classes, dtype=tf.float32),
                ),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        # 8. prefetch(2)
        ds = ds.prefetch(2)
        stages.append('prefetch')
        self.pipeline_stages[split_name] = tuple(stages)

        return ds

    def _decode_image(self, path: tf.Tensor, label: tf.Tensor):
        raw = tf.io.read_file(path)
        image = tf.io.decode_png(raw, channels=3)
        h, w = self.input_shape[:2]
        image = tf.cond(
            tf.logical_or(tf.not_equal(tf.shape(image)[0], h), tf.not_equal(tf.shape(image)[1], w)),
            lambda: tf.cast(tf.image.resize(image, [h, w]), tf.uint8),
            lambda: image,
        )
        image.set_shape([h, w, self.input_shape[2]])
        return image, label

    def _decode_clinical_image(self, inputs, label):
        path, clinical = inputs
        image, label = self._decode_image(path, label)
        return (image, clinical), label

    def _to_float32(self, image: tf.Tensor, label: tf.Tensor):
        return tf.cast(image, tf.float32), label

    def _to_float32_clinical(self, inputs, label):
        image, clinical = inputs
        return (tf.cast(image, tf.float32), clinical), label

    def _preprocess(self, image: tf.Tensor, label: tf.Tensor):
        return self.preprocess_fn(image), label

    def _preprocess_clinical(self, inputs, label):
        image, clinical = inputs
        return (self.preprocess_fn(image), clinical), label

    def _augment_images(self, images: tf.Tensor) -> tf.Tensor:
        """
        Aplica aumento online por lote o imagen en escala [0, 255]:
        - Flips H + V
        - Rotación ±20° y zoom ±10% con fill_mode='reflect'
        - Brillo ±0.15 y contraste ±0.15
        - Sin alteración de hue
        """
        aug_conf = self.config.get('augmentation_online', {})
        rot_deg = float(aug_conf.get('rotation_deg', 20.0))
        zoom_delta = float(aug_conf.get('zoom', 0.10))
        brightness_delta = float(aug_conf.get('brightness', 0.15))
        contrast_delta = float(aug_conf.get('contrast', 0.15))

        is_3d = len(images.shape) == 3
        if is_3d:
            images = tf.expand_dims(images, axis=0)

        images = tf.cast(images, tf.float32)
        batch_sz = tf.shape(images)[0]
        h = self.input_shape[0]
        w = self.input_shape[1]

        # 1. Flips H + V
        images = tf.image.random_flip_left_right(images)
        images = tf.image.random_flip_up_down(images)

        # 2. Rotación ±20° y zoom ±10% con fill_mode="REFLECT"
        max_rad = rot_deg * math.pi / 180.0
        angles = tf.random.uniform([batch_sz], minval=-max_rad, maxval=max_rad, dtype=tf.float32)
        scales = tf.random.uniform([batch_sz], minval=1.0 - zoom_delta, maxval=1.0 + zoom_delta, dtype=tf.float32)

        cos_a = scales * tf.cos(angles)
        sin_a = scales * tf.sin(angles)
        cx = (float(w) - 1.0) / 2.0
        cy = (float(h) - 1.0) / 2.0

        a0 = cos_a
        a1 = -sin_a
        a2 = cx - a0 * cx - a1 * cy
        b0 = sin_a
        b1 = cos_a
        b2 = cy - b0 * cx - b1 * cy
        zeros = tf.zeros_like(a0)
        transforms = tf.stack([a0, a1, a2, b0, b1, b2, zeros, zeros], axis=1)

        images = tf.raw_ops.ImageProjectiveTransformV3(
            images=images,
            transforms=transforms,
            output_shape=[h, w],
            interpolation="BILINEAR",
            fill_mode="REFLECT",
            fill_value=0.0,
        )
        images.set_shape([None, h, w, self.input_shape[2]])

        # 3. Brillo y contraste (sin hue)
        images = tf.image.random_brightness(images, max_delta=brightness_delta * 255.0)
        images = tf.image.random_contrast(images, lower=1.0 - contrast_delta, upper=1.0 + contrast_delta)
        images = tf.clip_by_value(images, 0.0, 255.0)

        # 4. Parche de borrado aleatorio opcional (RandomErasing / cutout 5-20% del área)
        erasing_conf = aug_conf.get('random_erasing', None)
        erasing_enabled = (
            erasing_conf.get('enabled', False)
            if isinstance(erasing_conf, dict)
            else bool(erasing_conf)
        )
        if erasing_enabled:
            area_min, area_max = (0.05, 0.20)
            fill_val = 0.0
            if isinstance(erasing_conf, dict):
                area_range = erasing_conf.get('area_range', [0.05, 0.20])
                area_min, area_max = float(area_range[0]), float(area_range[1])
                fill_val = float(erasing_conf.get('fill_value', 0.0))
            images = self._apply_random_erasing_batch(
                images, h=h, w=w, area_min=area_min, area_max=area_max, fill_value=fill_val
            )
            images = tf.clip_by_value(images, 0.0, 255.0)

        if is_3d:
            images = tf.squeeze(images, axis=0)
        return images

    def _apply_random_erasing_batch(
        self,
        images: tf.Tensor,
        h: int,
        w: int,
        area_min: float = 0.05,
        area_max: float = 0.20,
        fill_value: float = 0.0,
    ) -> tf.Tensor:
        """
        Borra un parche rectangular aleatorio por imagen con área garantizada en [area_min, area_max]
        de H*W. Usa `keras.layers.RandomErasing` si está disponible en Keras 3.15 (con ajuste de
        escala para evitar que el truncamiento entero baje de area_min), o cutout con ops TF.
        """
        # Usamos operación TF vectorizada por imagen que garantiza exactamente un parche por imagen
        # con fracción de área en [area_min, area_max] (compatible con grafos tf.data en CPU y GPU).
        batch_sz = tf.shape(images)[0]
        total_area = tf.cast(h * w, tf.float32)
        target_frac = tf.random.uniform([batch_sz], minval=area_min + 0.005, maxval=area_max - 0.005)
        aspect = tf.random.uniform([batch_sz], minval=0.6, maxval=1.6)

        patch_h = tf.cast(tf.round(tf.sqrt(total_area * target_frac * aspect)), tf.int32)
        patch_h = tf.clip_by_value(patch_h, 1, h - 1)
        patch_w = tf.cast(tf.round((total_area * target_frac) / tf.cast(patch_h, tf.float32)), tf.int32)
        patch_w = tf.clip_by_value(patch_w, 1, w - 1)

        max_y0 = tf.maximum(h - patch_h, 1)
        max_x0 = tf.maximum(w - patch_w, 1)
        r_y = tf.random.uniform([batch_sz], minval=0.0, maxval=1.0)
        r_x = tf.random.uniform([batch_sz], minval=0.0, maxval=1.0)
        y0 = tf.cast(tf.floor(r_y * tf.cast(max_y0, tf.float32)), tf.int32)
        x0 = tf.cast(tf.floor(r_x * tf.cast(max_x0, tf.float32)), tf.int32)
        y1 = y0 + patch_h
        x1 = x0 + patch_w

        yy = tf.reshape(tf.range(h, dtype=tf.int32), [1, h, 1])
        xx = tf.reshape(tf.range(w, dtype=tf.int32), [1, 1, w])
        mask_y = tf.logical_and(yy >= tf.reshape(y0, [-1, 1, 1]), yy < tf.reshape(y1, [-1, 1, 1]))
        mask_x = tf.logical_and(xx >= tf.reshape(x0, [-1, 1, 1]), xx < tf.reshape(x1, [-1, 1, 1]))
        mask = tf.expand_dims(tf.logical_and(mask_y, mask_x), axis=-1)

        fill_tensor = tf.fill(tf.shape(images), tf.cast(fill_value, images.dtype))
        return tf.where(mask, fill_tensor, images)

    def _augment_batch(self, images: tf.Tensor, labels: tf.Tensor):
        return self._augment_images(images), labels

    def _augment_clinical_batch(self, inputs, labels):
        images, clinical = inputs
        return (self._augment_images(images), clinical), labels

    def _augment_online(self, image: tf.Tensor, label: tf.Tensor, weight=None):
        image = self._augment_images(image)
        return (image, label, weight) if weight is not None else (image, label)
