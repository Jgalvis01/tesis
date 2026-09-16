import cv2
import numpy as np

class ROISegmenter:
    """
    Segmentación opcional de la región de interés (ROI) usando umbral Otsu.
    """
    
    @staticmethod
    def apply(image: np.ndarray, active=False) -> np.ndarray:
        """
        Extrae la ROI si está activo.
        """
        if not active:
            return image
            
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Filtro Gaussiano para suavizar
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Otsu's thresholding
        _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Encontrar contornos
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if not contours:
            return image
            
        # Tomar el contorno más grande asumiendo que es la lesión
        largest_contour = max(contours, key=cv2.contourArea)
        mask = np.zeros_like(gray)
        cv2.drawContours(mask, [largest_contour], -1, 255, thickness=cv2.FILLED)
        
        # Aplicar máscara
        result = cv2.bitwise_and(image, image, mask=mask)
        return result
