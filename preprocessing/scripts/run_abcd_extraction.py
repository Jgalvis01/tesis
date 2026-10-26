"""
Extrae descriptores clínicos ABCD a partir de un directorio de imágenes PNG preprocesadas.

Diferencia respecto a training/scripts/prepare_abcd.py:
- `preprocessing/scripts/run_abcd_extraction.py` (este script) lee las imágenes PNG de
  `preprocessing/data/processed/` y escribe una tabla CSV cruda con las características ABCD por `image_id`.
- `training/scripts/prepare_abcd.py` toma ese CSV y el archivo de split persistido para ajustar y guardar
  el escalador (`StandardScaler`) exclusivamente sobre la partición `train` (sin fuga hacia `val`/`test`).
"""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing.abcd_features import extract_features


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image_dir")
    parser.add_argument("output_csv")
    args = parser.parse_args()
    paths = sorted(Path(args.image_dir).rglob("*.png"))
    frame = extract_features(paths)
    output = Path(args.output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False)


if __name__ == "__main__":
    main()
