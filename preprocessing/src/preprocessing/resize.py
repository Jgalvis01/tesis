import cv2
import numpy as np

class Resizer:
    """
    Ajuste a resolución fija. Estrategias: resize directo, padding o crop.
    """
    
    @staticmethod
    def apply(image: np.ndarray, target_size=(224, 224), strategy='pad') -> np.ndarray:
        """
        Aplica redimensionado.
        """
        if strategy == 'resize':
            return cv2.resize(image, target_size, interpolation=cv2.INTER_AREA)
        elif strategy == 'pad':
            # Padding para mantener aspect ratio
            h, w = image.shape[:2]
            target_w, target_h = target_size
            scale = min(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            top = (target_h - new_h) // 2
            bottom = target_h - new_h - top
            left = (target_w - new_w) // 2
            right = target_w - new_w - left
            
            return cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])
        elif strategy == 'crop':
            # Center crop
            h, w = image.shape[:2]
            target_w, target_h = target_size
            # Resize primero el lado más corto
            scale = max(target_w / w, target_h / h)
            new_w, new_h = int(w * scale), int(h * scale)
            resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
            
            start_x = (new_w - target_w) // 2
            start_y = (new_h - target_h) // 2
            return resized[start_y:start_y+target_h, start_x:start_x+target_w]
        else:
            raise ValueError(f"Estrategia de redimensionado no soportada: {strategy}")
