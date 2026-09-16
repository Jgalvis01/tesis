import yaml
from pathlib import Path

class ConfigLoader:
    """
    Carga de la configuración del pipeline desde YAML.
    """
    
    @staticmethod
    def load(filepath: str | Path) -> dict:
        """
        Carga y parsea el archivo YAML.
        """
        path = Path(filepath)
        if not path.exists():
            raise FileNotFoundError(f"Archivo de configuración no encontrado en: {path}")
            
        with open(path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
            
        return config if config else {}
