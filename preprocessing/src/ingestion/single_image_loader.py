import cv2
import numpy as np
from pathlib import Path

class SingleImageLoader:
    """
    Interfaz para cargar una sola imagen.
    Recibe una ruta, produce un elemento de trabajo.
    """
    def __init__(self, filepath: str | Path):
        self.filepath = Path(filepath)

    def load(self) -> np.ndarray:
        """
        Carga la imagen desde la ruta.
        Returns:
            np.ndarray: Imagen cargada en formato RGB.
        """
        if not self.filepath.exists():
            raise FileNotFoundError(f"Imagen no encontrada en: {self.filepath}")
        
        image = cv2.imread(str(self.filepath))
        if image is None:
            raise ValueError(f"No se pudo decodificar la imagen en: {self.filepath}")
            
        # OpenCV usa BGR por defecto, convertir a RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return image
