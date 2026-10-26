"""Pruebas para B1: splits desde CSV, StratifiedGroupKFold 7/6 seed 42, sin lesion_id en dos splits y hash en run_config.json."""

import json
from pathlib import Path
import pandas as pd
import pytest

from src.data.splits import (
    make_split_grouped,
    make_split_random,
    validate_split,
    save_split,
    load_split,
)
from src.training.callbacks import save_run_config
from src.utils.hashing import compute_file_hash


def _synthetic_metadata() -> pd.DataFrame:
    rows = []
    classes = ("akiec", "bcc", "bkl", "df", "mel", "nv", "vasc")
    # 70 lesiones, 2 imágenes por lesión -> 140 imágenes
    for lesion_idx in range(70):
        dx = classes[lesion_idx % len(classes)]
        for view in range(2):
            rows.append({
                "image_id": f"ISIC_{lesion_idx:04d}_{view}",
                "lesion_id": f"HAM_{lesion_idx:04d}",
                "dx": dx,
            })
    return pd.DataFrame(rows)


def test_grouped_split_keeps_lesions_together_and_stratifies():
    meta = _synthetic_metadata()
    split = make_split_grouped(meta, seed=42)
    validate_split(split, grouped=True)

    partitions = [
        set(split.loc[split["split"] == name, "lesion_id"])
        for name in ("train", "val", "test")
    ]
    assert not (partitions[0] & partitions[1])
    assert not (partitions[0] & partitions[2])
    assert not (partitions[1] & partitions[2])

    # Proporción aproximada 5/7 train (~71.4%), 1/7 val (~14.3%), 1/7 test (~14.3%)
    counts = split["split"].value_counts(normalize=True)
    assert 0.65 <= counts["train"] <= 0.78
    assert 0.10 <= counts["val"] <= 0.20
    assert 0.10 <= counts["test"] <= 0.20


def test_validate_split_rejects_leaked_lesion():
    meta = _synthetic_metadata()
    split = make_split_grouped(meta, seed=42)
    # Forzar fuga de una lesión entre train y test
    leaked_lesion = split.loc[split["split"] == "train", "lesion_id"].iloc[0]
    first_idx = split.index[split["lesion_id"] == leaked_lesion][0]
    split.loc[first_idx, "split"] = "test"
    with pytest.raises(ValueError, match="multiple partitions"):
        validate_split(split, grouped=True)


def test_persisted_grouped_split_csv_and_hash_in_run_config(tmp_path):
    real_csv = Path(__file__).resolve().parents[1] / "splits" / "ham10000_grouped_seed42.csv"
    assert real_csv.exists(), f"No existe el split oficial: {real_csv}"

    df = load_split(real_csv)
    validate_split(df, grouped=True)
    expected_hash = compute_file_hash(real_csv)
    assert expected_hash == "6fe64fac8a2a80c1"

    cfg = {
        "seed": 42,
        "recipe_name": "pretrained_v1",
        "split": {"protocol": "grouped", "csv": str(real_csv)},
    }
    rc_path = save_run_config(cfg, "test_run", experiments_dir=str(tmp_path))
    data = json.loads(rc_path.read_text(encoding="utf-8"))
    assert data["split_hash"] == expected_hash


def test_random_split_is_reproducible():
    meta = _synthetic_metadata()
    first = make_split_random(meta, seed=42)
    second = make_split_random(meta, seed=42)
    assert first["split"].tolist() == second["split"].tolist()
