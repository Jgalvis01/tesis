import pandas as pd
from typing import List, Dict

class MetadataLinker:
    """
    Vincula las referencias de imágenes (escaneadas) con la metadata curada del CSV.
    """
    
    @staticmethod
    def link(image_references: List[Dict[str, str]], common_metadata: pd.DataFrame) -> pd.DataFrame:
        """
        Une las referencias con su metadata.
        Args:
            image_references: Lista de diccionarios con 'id' y 'path'.
            common_metadata: DataFrame con el esquema común (image_id, label, group_id, source).
        Returns:
            DataFrame con el merge interno entre imágenes disponibles en disco y metadatos.
        """
        refs_df = pd.DataFrame(image_references)
        # Hacemos un merge interno. Se descartarán imágenes sin metadata, o metadata sin imagen.
        linked_df = pd.merge(refs_df, common_metadata, left_on='id', right_on='image_id', how='inner')
        return linked_df
