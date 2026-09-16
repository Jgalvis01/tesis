import numpy as np

class Normalizer:
    """
    Normalización de imagen.
    """
    
    @staticmethod
    def apply(image: np.ndarray, strategy='imagenet_standardization') -> np.ndarray:
        """
        Aplica normalización a la imagen.
        """
        img_float = image.astype(np.float32)
        
        if strategy == 'scale_0_1':
            # Escalado a [0, 1]
            return img_float / 255.0
        elif strategy == 'imagenet_standardization':
            # Estandarización con media y desviación de ImageNet
            # ImageNet RGB mean and std (usualmente en [0, 1] pero ajustamos para [0, 255])
            mean = np.array([0.485, 0.456, 0.406]) * 255.0
            std = np.array([0.229, 0.224, 0.225]) * 255.0
            return (img_float - mean) / std
        else:
            raise ValueError(f"Estrategia de normalización no soportada: {strategy}")
