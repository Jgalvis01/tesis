"""
Ajusta (fit) y guarda el escalador de características ABCD exclusivamente sobre la partición train.

Diferencia respecto a preprocessing/scripts/run_abcd_extraction.py:
- `preprocessing/scripts/run_abcd_extraction.py` calcula los descriptores geométricos/colorimétricos
  ABCD a partir de las imágenes PNG preprocesadas y genera un archivo CSV de características.
- `training/scripts/prepare_abcd.py` (este script) consume dicho CSV junto con el split persistido
  (`splits/ham10000_*_seed*.csv`), filtra únicamente las filas de `split == "train"` para evitar fuga
  de datos, ajusta el `StandardScaler` (`abcd_scaler.py`) y serializa los estadísticos para entrenamiento.
"""

import argparse
from pathlib import Path
import pandas as pd
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.abcd_scaler import fit_scaler, save_scaler
from src.data.splits import load_split


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("features_csv")
    parser.add_argument("split_csv")
    parser.add_argument("output_scaler")
    args = parser.parse_args()
    features = pd.read_csv(args.features_csv)
    split = load_split(args.split_csv)
    train_ids = set(split.loc[split["split"] == "train", "image_id"])
    train = features[features["image_id"].isin(train_ids)]
    if train.empty:
        raise ValueError("No ABCD features match the train partition.")
    save_scaler(fit_scaler(train), args.output_scaler)
    print(args.output_scaler)


if __name__ == "__main__":
    main()
