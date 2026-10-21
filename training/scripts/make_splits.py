"""Create the persisted HAM10000 split used by all training experiments."""

import argparse
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data.splits import make_split_grouped, make_split_random, save_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("metadata_csv")
    parser.add_argument("--protocol", choices=("grouped", "random"), default="grouped")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    metadata = pd.read_csv(args.metadata_csv)
    split = (
        make_split_grouped(metadata, args.seed)
        if args.protocol == "grouped"
        else make_split_random(metadata, args.seed)
    )
    output_dir = (
        Path(args.output_dir) if args.output_dir
        else Path(__file__).resolve().parents[1] / "splits"
    )
    output = output_dir / f"ham10000_{args.protocol}_seed{args.seed}.csv"
    save_split(split, output, grouped=args.protocol == "grouped")
    print(output)


if __name__ == "__main__":
    main()
