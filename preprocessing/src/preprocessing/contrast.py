import cv2
import numpy as np

class ContrastEnhancer:
    """
    Mejora de contraste (CLAHE) y corrección de iluminación condicional.
    """
    
    @staticmethod
    def apply(image: np.ndarray, apply_clahe=True, clip_limit=2.0) -> np.ndarray:
        """
        Aplica CLAHE sobre el canal de luminancia.
        """
        if not apply_clahe:
            return image
            
        # Convertir a espacio de color LAB
        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        
        # Aplicar CLAHE al canal L
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        
        # Merge y convertir de vuelta a RGB
        limg = cv2.merge((cl, a, b))
        result = cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)
        
        return result
