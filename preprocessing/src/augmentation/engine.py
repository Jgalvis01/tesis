import numpy as np
import albumentations as A

from src.augmentation.geometric import GeometricAugmenter
from src.augmentation.photometric import PhotometricAugmenter


class AugmentationEngine:
    """
    Motor de aumento de datos. Combina transformaciones geométricas
    y fotométricas en un solo pipeline config-driven.
    
    Es al aumento lo que el Orchestrator es al preprocesamiento:
    una clase orquestadora que construye el pipeline de transformaciones
    a partir de la configuración y lo aplica a imágenes individuales.
    
    Uso:
        engine = AugmentationEngine(config['augmentation'])
        variants = engine.augment(image, n_variants=3)
    """

    def __init__(self, config: dict):
        """
        Args:
            config: Sección 'augmentation' completa del pipeline_config.yaml.
        """
        self.config = config
        self.pipeline = self._build_pipeline()

    def _build_pipeline(self) -> A.Compose:
        """
        Construye el pipeline combinado de todas las transformaciones
        (geométricas + fotométricas) en un solo A.Compose.
        
        Returns:
            A.Compose con todas las transformaciones configuradas.
        """
        transforms = []

        # ── Transformaciones geométricas ────────────────────────────────
        geo_conf = self.config.get('geometric', {})
        geo_pipeline = GeometricAugmenter.get_transform(geo_conf)
        transforms.extend(geo_pipeline.transforms)

        # ── Transformaciones fotométricas ───────────────────────────────
        photo_conf = self.config.get('photometric', {})
        photo_pipeline = PhotometricAugmenter.get_transform(photo_conf)
        transforms.extend(photo_pipeline.transforms)

        return A.Compose(transforms)

    def augment(self, image: np.ndarray, n_variants: int = 1) -> list:
        """
        Genera n_variants copias aumentadas de una imagen.
        
        Cada variante aplica las transformaciones con semillas aleatorias
        diferentes, produciendo variaciones distintas de la misma imagen.
        
        Args:
            image: Imagen uint8 RGB [0,255], típicamente 224×224×3.
            n_variants: Número de variantes aumentadas a generar.
        
        Returns:
            Lista de n_variants imágenes aumentadas (np.ndarray uint8).
        """
        variants = []
        for _ in range(n_variants):
            augmented = self.pipeline(image=image)['image']
            variants.append(augmented)
        return variants

    def get_transform_names(self) -> list:
        """
        Retorna los nombres de las transformaciones activas en el pipeline.
        Útil para registrar en el manifest qué se aplicó.
        
        Returns:
            Lista de nombres de las transformaciones (ej. ['Rotate', 'HorizontalFlip', ...]).
        """
        return [t.__class__.__name__ for t in self.pipeline.transforms]
