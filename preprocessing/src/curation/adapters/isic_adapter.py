import pandas as pd
from pathlib import Path
from .base_adapter import BaseAdapter

class ISICAdapter(BaseAdapter):
    """
    Adaptador específico para datasets ISIC (ej. 2019).
    """
    def __init__(self, metadata_path: str | Path):
        self.metadata_path = Path(metadata_path)

    def load_metadata(self) -> pd.DataFrame:
        if not self.metadata_path.exists():
            raise FileNotFoundError(f"No se encontró metadata en: {self.metadata_path}")
        return pd.read_csv(self.metadata_path)

    def to_common_schema(self, raw_metadata: pd.DataFrame) -> pd.DataFrame:
        df = pd.DataFrame()
        # Esto dependerá del formato exacto del CSV ISIC, usamos placeholders lógicos
        df['image_id'] = raw_metadata['image']
        df['label'] = raw_metadata['diagnosis'] if 'diagnosis' in raw_metadata else 'unknown'
        df['group_id'] = raw_metadata['lesion_id'] if 'lesion_id' in raw_metadata else raw_metadata['image']
        df['source'] = 'ISIC'
        return df
