import cv2
import numpy as np
from pathlib import Path

class ImageWriter:
    """
    Escritura de imágenes procesadas a disco.
    Espera imágenes RGB uint8 [0, 255].
    """
    
    @staticmethod
    def save(image: np.ndarray, output_path: str | Path, format: str = 'png') -> bool:
        """
        Guarda la imagen en el disco.
        La imagen debe estar en RGB uint8 [0, 255].
        """
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        try:
            # Asegurar que la imagen es uint8
            if image.dtype != np.uint8:
                image = np.clip(image * 255.0, 0, 255).astype(np.uint8)
            
            # cv2 espera BGR para guardar
            out_img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            cv2.imwrite(str(path.with_suffix(f'.{format}')), out_img)
            return True
        except Exception:
            return False
