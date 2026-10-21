"""Reproducible image-level and lesion-grouped HAM10000 splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def make_split_grouped(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign all images from a lesion to the same train/validation/test split."""
    required = {"image_id", "lesion_id", "dx"}
    missing = required.difference(meta.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")
    result = meta.reset_index(drop=True).copy()
    result["split"] = "train"
    outer = StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
    _, test_idx = next(outer.split(result, result["dx"], groups=result["lesion_id"]))
    result.loc[test_idx, "split"] = "test"
    train_val = result.drop(index=test_idx)
    inner = StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
    _, val_pos = next(
        inner.split(train_val, train_val["dx"], groups=train_val["lesion_id"])
    )
    result.loc[train_val.index[val_pos], "split"] = "val"
    return result


def make_split_random(meta: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Assign images using the paper-compatible stratified random protocol."""
    required = {"image_id", "lesion_id", "dx"}
    missing = required.difference(meta.columns)
    if missing:
        raise ValueError(f"Metadata missing required columns: {sorted(missing)}")
    result = meta.reset_index(drop=True).copy()
    train, temporary = train_test_split(
        result, test_size=0.30, stratify=result["dx"], random_state=seed
    )
    validation, test = train_test_split(
        temporary, test_size=0.50, stratify=temporary["dx"], random_state=seed
    )
    result["split"] = "train"
    result.loc[validation.index, "split"] = "val"
    result.loc[test.index, "split"] = "test"
    return result


def validate_split(split_df: pd.DataFrame, grouped: bool = True) -> None:
    """Raise an explicit error when a persisted split violates its contract."""
    expected = {"image_id", "lesion_id", "dx", "split"}
    missing = expected.difference(split_df.columns)
    if missing:
        raise ValueError(f"Split CSV missing required columns: {sorted(missing)}")
    if set(split_df["split"].unique()) != {"train", "val", "test"}:
        raise ValueError("Split must contain exactly train, val and test rows.")
    if grouped:
        groups = [
            set(split_df.loc[split_df["split"] == name, "lesion_id"])
            for name in ("train", "val", "test")
        ]
        if any(groups[i].intersection(groups[j]) for i in range(3) for j in range(i)):
            raise ValueError("Grouped split contains a lesion in multiple partitions.")


def save_split(split_df: pd.DataFrame, path: str | Path, grouped: bool = True) -> None:
    validate_split(split_df, grouped=grouped)
    columns = ["image_id", "lesion_id", "dx", "split"]
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    split_df[columns].to_csv(output, index=False)


def load_split(csv_path: str | Path) -> pd.DataFrame:
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Split CSV not found: {path}")
    split = pd.read_csv(path)
    required = {"image_id", "split"}
    missing = required.difference(split.columns)
    if missing:
        raise ValueError(f"{path} missing required columns: {sorted(missing)}")
    values = set(split["split"].dropna().unique())
    if not values.issubset({"train", "val", "test"}):
        raise ValueError(f"Invalid split values in {path}: {sorted(values)}")
    if split["image_id"].duplicated().any():
        raise ValueError(f"Split contains duplicate image_id values: {path}")
    return split
