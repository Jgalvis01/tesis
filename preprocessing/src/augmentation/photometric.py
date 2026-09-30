import albumentations as A
import numpy as np


class PhotometricAugmenter:
    """
    Aumentos fotométricos usando Albumentations.
    
    Transformaciones incluidas:
    - Jitter de brillo y contraste (A.RandomBrightnessContrast)
    - Cambios de saturación (A.HueSaturationValue)
    
    Todos los parámetros se leen del diccionario de configuración
    (sección augmentation.photometric del pipeline_config.yaml).
    """

    @staticmethod
    def get_transform(config: dict) -> A.Compose:
        """
        Construye y retorna el pipeline de transformaciones fotométricas.
        
        Args:
            config: Diccionario con los parámetros fotométricos del YAML.
                    Claves esperadas: brightness_delta, contrast_delta,
                    saturation_delta.
        
        Returns:
            A.Compose con las transformaciones fotométricas configuradas.
        """
        brightness_delta = config.get('brightness_delta', 0.1)
        contrast_delta = config.get('contrast_delta', 0.1)
        saturation_delta = config.get('saturation_delta', 0.1)
        blur_sigma_limit = config.get('blur_sigma_limit', [0.1, 1.0])

        return A.Compose([
            # ── Jitter de brillo y contraste ────────────────────────────
            A.RandomBrightnessContrast(
                brightness_limit=brightness_delta,
                contrast_limit=contrast_delta,
                p=0.5
            ),
            # ── Desenfoque Gaussiano (Gaussian Blur) ────────────────────
            # Previene el sobreajuste a detalles granulares y ruido de la cámara
            A.GaussianBlur(
                sigma_limit=(blur_sigma_limit[0], blur_sigma_limit[1]),
                p=0.3
            ),
            # ── Cambios de saturación ───────────────────────────────────
            # hue_shift_limit=0: no cambiamos el tono (hue), solo saturación.
            # En dermatoscopia, cambiar el hue puede crear colores irreales
            # que confundan al modelo.
            A.HueSaturationValue(
                hue_shift_limit=0,
                sat_shift_limit=int(saturation_delta * 100),  # 0.1 → ±10
                val_shift_limit=0,
                p=0.5
            )
        ])
