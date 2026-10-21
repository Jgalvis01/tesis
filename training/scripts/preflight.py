"""Validaciones previas a una corrida de entrenamiento."""

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml


EXPECTED_PROTOCOLS = {
    "E1_B": "grouped",
    "E2_B": "grouped",
    "E3_B": "grouped",
    "E4_B": "grouped",
    "E7_A": "random",
    "E7_A_sin_abcd": "random",
    "E7_A_con_abcd": "random",
}


def _resolve(path_text: str, base_dir: Path) -> Path:
    path = Path(path_text)
    return path if path.is_absolute() else (base_dir / path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Preflight del entrenamiento")
    parser.add_argument("--experiment", required=True, choices=sorted(EXPECTED_PROTOCOLS))
    parser.add_argument("--config", default="config/training_config.yaml")
    parser.add_argument("--skip-tests", action="store_true")
    args = parser.parse_args()

    training_dir = Path(__file__).resolve().parents[1]
    config_path = _resolve(args.config, training_dir)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    split = config.get("split", {})
    protocol = EXPECTED_PROTOCOLS[args.experiment]
    expected_csv = f"ham10000_{protocol}_seed{split.get('seed', config.get('seed', 42))}.csv"
    split_csv = _resolve(split.get("csv", ""), training_dir)

    errors = []
    if split.get("protocol") != protocol:
        errors.append(f"split.protocol={split.get('protocol')!r}; esperado {protocol!r}")
    if split_csv.name != expected_csv:
        errors.append(f"split.csv={split_csv.name!r}; esperado {expected_csv!r}")
    if not split_csv.is_file():
        errors.append(f"no existe el split: {split_csv}")
    else:
        frame = pd.read_csv(split_csv)
        required = {"image_id", "lesion_id", "dx", "split"}
        missing = required.difference(frame.columns)
        if missing:
            errors.append(f"faltan columnas del split: {sorted(missing)}")
        if set(frame["split"].dropna()) != {"train", "val", "test"}:
            errors.append("el split debe contener train, val y test")
        print(f"split_hash={hashlib.sha256(split_csv.read_bytes()).hexdigest()[:16]}")
        print(f"conteos={frame.groupby('split').size().to_dict()}")

    if config.get("use_augmented", False):
        errors.append("use_augmented debe ser false")

    env_check = subprocess.run(
        [sys.executable, "scripts/check_env.py"],
        cwd=training_dir,
        check=False,
    )
    if env_check.returncode:
        errors.append("scripts/check_env.py fallo")

    clinical = config.get("clinical_features", {})
    if clinical.get("enabled"):
        for key in ("csv", "scaler"):
            path = _resolve(clinical.get(key, ""), training_dir)
            if not path.is_file():
                errors.append(f"no existe clinical_features.{key}: {path}")

    if config.get("roi_crop", False):
        roi_dir = _resolve(
            config.get("roi_dir", "../preprocessing/data/processed_roi"),
            training_dir,
        )
        if not roi_dir.is_dir():
            errors.append(f"no existe el directorio ROI: {roi_dir}")

    if not args.skip_tests:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "tests", "-q"],
            cwd=training_dir,
            check=False,
        )
        if result.returncode:
            errors.append("las pruebas de training/tests fallaron")

    if errors:
        print("PREFLIGHT FAILED", file=sys.stderr)
        for error in errors:
            print(f"- {error}", file=sys.stderr)
        return 1

    print(f"PREFLIGHT OK: {args.experiment}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
