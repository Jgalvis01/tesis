"""
Pruebas para B12 (`test_run_config.py`):
`run_config.json` incluye commit git, hash del split, receta, semilla,
versiones TF/Keras/driver, parámetros (totales y entrenables) y `checkpoint_path`.
"""

import json
from pathlib import Path

from src.training.callbacks import save_run_config


def test_run_config_contains_all_required_metadata(tmp_path):
    split_csv = Path(__file__).resolve().parents[1] / "splits" / "ham10000_grouped_seed42.csv"
    cfg = {
        "recipe_name": "pretrained_v1",
        "seed": 42,
        "split": {"protocol": "grouped", "csv": str(split_csv)},
    }
    metadata = {
        "total_params": 7_301_703,
        "trainable_params": 7_134_407,
        "checkpoint_path": str(tmp_path / "run_01_phase2" / "best_model.keras"),
    }
    path = save_run_config(
        cfg,
        run_id="run_01",
        experiments_dir=str(tmp_path),
        label_map={"akiec": 0, "mel": 4},
        hw_info={"gpu_names": ["NVIDIA RTX A4000"], "mixed_precision": True},
        metadata=metadata,
    )

    data = json.loads(path.read_text(encoding="utf-8"))
    assert len(data["git_commit"]) >= 7 and data["git_commit"] != "unknown"
    assert data["split_hash"] == "6fe64fac8a2a80c1"
    assert data["recipe"] == "pretrained_v1"
    assert data["seed"] == 42
    assert "tensorflow" in data["versions"] and data["versions"]["tensorflow"]
    assert "keras" in data["versions"] and data["versions"]["keras"]
    assert "driver" in data["versions"] and data["versions"]["driver"]
    assert data["parameters"] == {"total": 7_301_703, "trainable": 7_134_407}
    assert data["checkpoint_path"].endswith("best_model.keras")

