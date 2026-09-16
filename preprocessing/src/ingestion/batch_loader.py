from pathlib import Path
from typing import List, Dict

class BatchLoader:
    """
    Escanea un directorio, filtra por extensión válida, construye una cola de referencias.
    """
    VALID_EXTENSIONS = {'.jpg', '.jpeg', '.png'}

    def __init__(self, directory_path: str | Path):
        self.directory_path = Path(directory_path)

    def scan(self) -> List[Dict[str, str]]:
        """
        Escanea el directorio y devuelve referencias de las imágenes.
        Returns:
            List[Dict[str, str]]: Lista de diccionarios con 'id' y 'path'.
        """
        if not self.directory_path.is_dir():
            raise NotADirectoryError(f"El directorio no existe: {self.directory_path}")

        references = []
        for file_path in self.directory_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.VALID_EXTENSIONS:
                references.append({
                    'id': file_path.stem,
                    'path': str(file_path)
                })
        
        return references
