import cv2
import numpy as np

class Denoiser:
    """
    Reducción de ruido y vello.
    """
    
    @staticmethod
    def apply(image: np.ndarray, median_kernel=3, remove_hair=True) -> np.ndarray:
        """
        Aplica filtro de mediana y, opcionalmente, remoción de vello (top-hat + inpainting).
        """
        # Filtro de mediana
        if median_kernel > 0:
            result = cv2.medianBlur(image, median_kernel)
        else:
            result = image.copy()
            
        # Eliminación de vello
        if remove_hair:
            # Convertir a grises
            grayScale = cv2.cvtColor(result, cv2.COLOR_RGB2GRAY)
            # Kernel morfológico
            kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (17, 17))
            # Blackhat / Tophat (dependiendo de la iluminación, usualmente blackhat extrae elementos oscuros del fondo claro)
            blackhat = cv2.morphologyEx(grayScale, cv2.MORPH_BLACKHAT, kernel)
            # Intensificar
            _, thresh2 = cv2.threshold(blackhat, 10, 255, cv2.THRESH_BINARY)
            # Inpainting
            result = cv2.inpaint(result, thresh2, 1, cv2.INPAINT_TELEA)
            
        return result
