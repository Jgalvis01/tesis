"""
Prueba en CPU de conteos por split (Adenda v3.3 punto 3 / v3.4 punto 3):
`DatasetLoader.load_split_frames()` con la receta real construye exactamente las mismas rutas que
`splits/ham10000_grouped_seed42.csv` en train, val y test, sin decodificar ninguna imagen.
Se omite si los datos procesados no están disponibles.
"""

from pathlib import Path

import pandas as pd
import pytest
import tensorflow as tf

from scripts.run_suite import _eval_recipe_config
from src.data.dataset_loader import DatasetLoader


def test_loader_path_counts_match_split_csv(monkeypatch):
    config = _eval_recipe_config("densenet121", 42, "pretrained_v1")
    if not Path(config["data_dir"]).exists():
        pytest.skip(f"Datos procesados no disponibles: {config['data_dir']}")

    def _no_image_io(*args, **kwargs):
        raise AssertionError("El conteo de rutas no debe leer ni decodificar imágenes")

    monkeypatch.setattr(tf.io, "read_file", _no_image_io)
    monkeypatch.setattr(tf.io, "decode_png", _no_image_io)

    loader = DatasetLoader(config, preprocess_fn=lambda x: x)
    frames = dict(zip(("train", "val", "test"), loader.load_split_frames()))

    split_csv = pd.read_csv(config["split"]["csv"])
    expected = split_csv["split"].value_counts().to_dict()
    assert expected == {"train": 7153, "val": 1431, "test": 1431}

    for name, df in frames.items():
        assert len(df) == expected[name], f"{name}: {len(df)} rutas vs {expected[name]} en el CSV"
        assert df["path"].is_unique
        assert set(df["image_id"]) == set(split_csv.loc[split_csv["split"] == name, "image_id"])
