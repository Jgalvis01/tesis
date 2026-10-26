import albumentations as A
import numpy as np


class GeometricAugmenter:
    """
    Aumentos geométricos usando Albumentations.
    
    Transformaciones incluidas:
    - Rotación aleatoria (A.Rotate)
    - Flip horizontal y vertical (A.HorizontalFlip, A.VerticalFlip)
    - Zoom / escala + traslación + shear (A.Affine)
    
    Todos los parámetros se leen del diccionario de configuración
    (sección augmentation.geometric del pipeline_config.yaml).
    """

    @staticmethod
    def get_transform(config: dict) -> A.Compose:
        """
        Construye y retorna el pipeline de transformaciones geométricas.
        
        Args:
            config: Diccionario con los parámetros geométricos del YAML.
                    Claves esperadas: rotation_range, flip_horizontal,
                    flip_vertical, translation_fraction, zoom_range, shear_range.
        
        Returns:
            A.Compose con las transformaciones geométricas configuradas.
        """
        transforms = []

        # ── Rotación aleatoria ──────────────────────────────────────────
        rot_range = config.get('rotation_range', [-15, 15])
        transforms.append(
            A.Rotate(
                limit=(rot_range[0], rot_range[1]),
                p=0.5,
                border_mode=0  # cv2.BORDER_CONSTANT — relleno negro
            )
        )

        # ── Flips ───────────────────────────────────────────────────────
        if config.get('flip_horizontal', True):
            transforms.append(A.HorizontalFlip(p=0.5))

        if config.get('flip_vertical', True):
            transforms.append(A.VerticalFlip(p=0.5))

        # ── Zoom (escala) + Traslación + Shear — unificados en A.Affine
        trans_frac = config.get('translation_fraction', 0.1)
        zoom = config.get('zoom_range', [0.9, 1.1])
        shear_val = config.get('shear_range', 0.0)

        # A.Affine espera shear en grados; el config lo tiene como fracción
        # (ej. 0.1 = ~5.7°, convertimos a grados para mayor claridad)
        shear_degrees = shear_val * 45  # 0.1 → ±4.5°, rango razonable

        transforms.append(
            A.Affine(
                scale=(zoom[0], zoom[1]),
                translate_percent={
                    'x': (-trans_frac, trans_frac),
                    'y': (-trans_frac, trans_frac)
                },
                shear=(-shear_degrees, shear_degrees),
                border_mode=0,  # cv2.BORDER_CONSTANT — relleno negro
                p=0.5
            )
        )

        return A.Compose(transforms)
