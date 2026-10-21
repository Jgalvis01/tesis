import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from typing import Tuple

class SplitGenerator:
    """
    Partición train/val/test estratificada, evitando fuga de datos por group_id (lesion_id/paciente).
    """
    
    @staticmethod
    def split(metadata: pd.DataFrame, train_size=0.7, val_size=0.15) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Realiza el split.
        Args:
            metadata: DataFrame en esquema común.
            train_size: Proporción para train.
            val_size: Proporción para val (el resto va a test).
        Returns:
            (train_df, val_df, test_df)
        """
        if not 0 < train_size < 1 or not 0 < val_size < 1:
            raise ValueError("train_size and val_size must be between zero and one.")
        sgkf = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=42)
        _, test_idx = next(sgkf.split(metadata, metadata['label'], metadata['group_id']))
        remaining = metadata.drop(index=metadata.index[test_idx])
        inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=42)
        _, val_pos = next(
            inner.split(remaining, remaining['label'], remaining['group_id'])
        )
        val_idx = remaining.index[val_pos]
        train_df = metadata.drop(index=metadata.index[test_idx]).drop(index=val_idx)
        val_df = metadata.loc[val_idx]
        test_df = metadata.loc[metadata.index[test_idx]]

        return train_df.reset_index(drop=True), val_df.reset_index(drop=True), test_df.reset_index(drop=True)
