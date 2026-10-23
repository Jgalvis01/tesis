"""Validate the protocol-B pipeline sanity gate."""

import argparse
import json
import sys
from pathlib import Path

THRESHOLDS = {
    "accuracy": 0.72,
    "balanced_accuracy": 0.55,
    "macro_f1": 0.55,
    "mel_recall": 0.50,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment_dir")
    args = parser.parse_args()
    path = Path(args.experiment_dir) / "summary.json"
    if not path.exists():
        path = Path(args.experiment_dir) / "evaluation_summary.json"
    if not path.exists():
        print(f"Missing summary: {path}", file=sys.stderr)
        return 1
    summary = json.loads(path.read_text(encoding="utf-8"))
    values = {
        "accuracy": summary.get("accuracy"),
        "balanced_accuracy": summary.get("balanced_accuracy"),
        "macro_f1": summary.get("macro_f1", summary.get("macro_avg", {}).get("f1_score")),
        "mel_recall": summary.get("mel_recall", summary.get("recall_melanoma")),
    }
    failures = [
        f"{key}={value!r} < {threshold}"
        for key, threshold in THRESHOLDS.items()
        for value in [values[key]]
        if value is None or value < threshold
    ]
    if failures:
        print("GATE FAIL")
        print("\n".join(failures))
        return 1
    print("GATE PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
