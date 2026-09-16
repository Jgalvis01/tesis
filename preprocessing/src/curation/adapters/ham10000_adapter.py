import pandas as pd
from pathlib import Path
from .base_adapter import BaseAdapter

class HAM10000Adapter(BaseAdapter):
    """
    Adaptador específico para el dataset HAM10000.
    """
    def __init__(self, metadata_path: str | Path):
        self.metadata_path = Path(metadata_path)

    def load_metadata(self) -> pd.DataFrame:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"No se encontró metadata en: {self.metadata_path}")
        return pd.read_csv(self.metadata_path)

    def to_common_schema(self, raw_metadata: pd.DataFrame) -> pd.DataFrame:
        # Mapeo de columnas:
        # image_id -> image_id
        # dx -> label
        # lesion_id -> group_id (para agrupar lesiones del mismo paciente)
        # source -> constante 'HAM10000'
        
        df = pd.DataFrame()
        df['image_id'] = raw_metadata['image_id']
        df['label'] = raw_metadata['dx']
        df['group_id'] = raw_metadata['lesion_id']
        df['source'] = 'HAM10000'
        return df
