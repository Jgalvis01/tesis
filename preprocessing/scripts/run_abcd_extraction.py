"""Extract ABCD features from a directory of preprocessed images."""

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
