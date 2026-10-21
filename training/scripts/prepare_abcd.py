"""Fit the ABCD scaler exclusively on the persisted train partition."""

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
