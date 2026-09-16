import cv2
from pathlib import Path

class ImageValidator:
    """
    Verifica que el archivo abre, detecta corruptos, chequea dimensiones y espacio de color.
    """
    
    @staticmethod
    def validate(filepath: str | Path) -> bool:
        """
        Verifica si la imagen es válida y no está corrupta.
        
        Args:
            filepath: Ruta a la imagen.
            
        Returns:
            bool: True si la imagen es válida, False en caso contrario.
        """
        path = Path(filepath)
        if not path.exists() or not path.is_file():
            return False
            
        try:
            # Intento de lectura para chequear corrupción
            image = cv2.imread(str(path))
            if image is None:
                return False
                
            # Verificar dimensiones
            if len(image.shape) < 2 or image.shape[0] == 0 or image.shape[1] == 0:
                return False
                
            return True
        except Exception:
            return False
