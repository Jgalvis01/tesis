from abc import ABC, abstractmethod
import pandas as pd

class BaseAdapter(ABC):
    """
    Interfaz común para adaptadores de datasets.
    Aísla el formato propio de cada dataset del resto del pipeline.
    """
    
    @abstractmethod
    def load_metadata(self) -> pd.DataFrame:
        """
        Carga la metadata cruda del dataset.
        """
        pass
        
    @abstractmethod
    def to_common_schema(self, raw_metadata: pd.DataFrame) -> pd.DataFrame:
        """
        Traduce columnas nativas al esquema común.
        Esquema esperado: image_id, label, group_id, source
        """
        pass
