import pandas as pd
from pathlib import Path
from .base_adapter import BaseAdapter

class PH2Adapter(BaseAdapter):
    """
    Adaptador específico para el dataset PH2.
    """
    def __init__(self, metadata_path: str | Path):
        self.metadata_path = Path(metadata_path)

    def load_metadata(self) -> pd.DataFrame:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"No se encontró metadata en: {self.metadata_path}")
        # Usualmente el PH2 usa un formato delimitado o Excel, asumimos csv por simplicidad
        return pd.read_csv(self.metadata_path)

    def to_common_schema(self, raw_metadata: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame()
        df['image_id'] = raw_metadata['Name']
        df['label'] = raw_metadata['Clinical Diagnosis']
        df['group_id'] = raw_metadata['Name'] # En PH2, usualmente es 1 imagen por lesión
        df['source'] = 'PH2'
        return df
