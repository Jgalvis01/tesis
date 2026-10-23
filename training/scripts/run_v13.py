"""Run one v1.3 validation-only diagnostic configuration."""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import yaml

TRAINING_DIR = Path(__file__).resolve().parents[1]


def configuration(base, run):
    config = copy.deepcopy(base)
    config["experiments_dir"] = f"experiments/diag_E1B/runs/{run}"
    config["phase2"].update({
        "lr_schedule": "cosine_warmup",
        "lr_start": 1e-5,
        "lr_peak": 5e-5,
        "lr_end": 1e-6,
        "warmup_epochs": 2,
        "epochs": 40,
        "patience": 15,
    })
    config["callbacks"]["early_stopping"].update({
        "patience": 15,
        "min_epochs": 20,
    })
    if run in {"r2", "r3", "r4", "r5a", "r5b"}:
        config["class_weights"]["mode"] = "sqrt_balanced"
    if run == "r6":
        config["class_weights"]["mode"] = "none"
        config["sampling"] = "balanced"
        config["phase2"]["lr_peak"] = 1e-4
    if run in {"r3", "r4", "r5a", "r5b"}:
        config["batch_size"] = 64
        config["phase1"]["learning_rate"] = 3e-4
    if run == "r4":
        config["phase2"]["bn_trainable"] = True
    if run == "r5a":
        config["phase2"]["lr_peak"] = 2e-5
    if run == "r5b":
        config["phase2"]["lr_peak"] = 1e-4
    return config


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", choices=("r1", "r2", "r3", "r4", "r5a", "r5b", "r6"))
    args = parser.parse_args()
    with (TRAINING_DIR / "config/training_config.yaml").open() as handle:
        base = yaml.safe_load(handle)
    config = configuration(base, args.run)
    config["split"]["protocol"] = "grouped"
    config["split"]["csv"] = "splits/ham10000_grouped_seed42.csv"
    config_path = TRAINING_DIR / f"experiments/diag_E1B/{args.run}_config.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    command = [
        sys.executable,
        "train.py",
        "--architecture",
        "densenet121",
        "--config",
        str(config_path.relative_to(TRAINING_DIR)),
        "--protocol",
        "grouped",
        "--skip-test",
    ]
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=TRAINING_DIR, check=True)
    print(json.dumps({"run": args.run, "config": str(config_path)}, indent=2))


if __name__ == "__main__":
    main()
