"""Fit and persist the ABCD scaler without leaking validation/test statistics."""

from pathlib import Path

import joblib
import numpy as np
from sklearn.preprocessing import StandardScaler

ABCD_COLUMNS = [
    "asym_major", "asym_minor", "log_compactness", "solidity",
    "std_R", "std_G", "std_B", "entropy_gray", "delta_L",
    "diam_rel", "area_frac", "seg_ok",
]


def fit_scaler(train_df):
    scaler = StandardScaler()
    values = train_df[ABCD_COLUMNS].to_numpy(dtype=np.float32)
    if not np.isfinite(values).all():
        raise ValueError("ABCD train features contain NaN or infinite values.")
    scaler.fit(values)
    return scaler


def save_scaler(scaler, path):
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"scaler": scaler, "columns": ABCD_COLUMNS}, output)


def load_scaler(path):
    payload = joblib.load(path)
    if payload.get("columns") != ABCD_COLUMNS:
        raise ValueError("ABCD scaler columns do not match the fixed feature order.")
    return payload["scaler"]
