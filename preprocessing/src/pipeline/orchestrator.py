import numpy as np

class Orchestrator:
    """
    Motor que ejecuta las etapas de preprocesamiento según config.
    
    Este orquestador es exclusivamente el motor de preprocesamiento.
    El aumento de datos tiene su propio motor independiente
    (src/augmentation/engine.py) y su propio script CLI
    (scripts/run_augmentation.py).
    """
    def __init__(self, config: dict, registry):
        self.config = config
        self.registry = registry

    def process_image(self, image: np.ndarray, save_to_disk: bool = True) -> np.ndarray:
        """
        Aplica la secuencia de preprocesamiento a una imagen.
        
        Args:
            image: Imagen en formato RGB uint8.
            save_to_disk: Si es True, omite la normalización (se guarda como PNG uint8).
                          Si es False, aplica normalización (para alimentar el modelo en memoria).
        """
        result = image.copy()
        
        # 1. Resize
        resize_conf = self.config.get('image', {})
        resize_stage = self.registry.get('resize')
        result = resize_stage(
            result,
            target_size=tuple(resize_conf.get('target_size', [224, 224])),
            strategy=resize_conf.get('aspect_ratio_strategy', 'pad')
        )
        
        # 2. Denoise
        pre_conf = self.config.get('preprocessing', {})
        denoise_conf = pre_conf.get('denoise', {})
        if denoise_conf.get('active', False):
            denoise_stage = self.registry.get('denoise')
            result = denoise_stage(
                result,
                median_kernel=denoise_conf.get('median_kernel_size', 3),
                remove_hair=denoise_conf.get('remove_hair', True)
            )
            
        # 3. Contrast (CLAHE)
        contrast_conf = pre_conf.get('contrast', {})
        if contrast_conf.get('active', False):
            contrast_stage = self.registry.get('contrast')
            result = contrast_stage(
                result,
                apply_clahe=contrast_conf.get('apply_clahe', True),
                clip_limit=contrast_conf.get('clahe_clip_limit', 2.0)
            )
            
        # 4. ROI Segmentation (opcional)
        roi_conf = pre_conf.get('roi_segmentation', {})
        if roi_conf.get('active', False):
            roi_stage = self.registry.get('roi_segmentation')
            result = roi_stage(result, active=True)
            
        # 5. Normalize — solo en memoria para el modelo, NUNCA antes de guardar a PNG
        # La normalización transforma uint8 [0,255] a float32 [-2,2] (ImageNet),
        # lo cual destruye la imagen si se guarda como PNG.
        # Se aplica únicamente cuando save_to_disk=False (carga para entrenamiento).
        norm_conf = pre_conf.get('normalize', {})
        if not save_to_disk and norm_conf.get('active', False):
            norm_stage = self.registry.get('normalize')
            result = norm_stage(result, strategy=norm_conf.get('strategy', 'imagenet'))
            
        return result

