import pandas as pd

class Deduplicator:
    """
    Detección y manejo de duplicados.
    Opera siempre contra el esquema común, nunca contra las columnas nativas de un dataset.
    """
    
    @staticmethod
    def remove_duplicates(metadata: pd.DataFrame) -> pd.DataFrame:
        """
        Elimina filas donde el 'image_id' sea idéntico.
        """
        return metadata.drop_duplicates(subset=['image_id'], keep='first').reset_index(drop=True)
