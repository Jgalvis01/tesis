"""Deterministic ABCD feature extraction shared by training and inference."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .roi_segmentation import ROISegmenter

FEATURE_NAMES = [
    "asym_major", "asym_minor", "log_compactness", "solidity",
    "std_R", "std_G", "std_B", "entropy_gray", "delta_L",
    "diam_rel", "area_frac", "seg_ok",
]


def _iou(first, second):
    union = np.logical_or(first, second).sum()
    return float(np.logical_and(first, second).sum() / union) if union else 1.0


def extract_abcd(image: np.ndarray) -> dict:
    mask, seg_ok = ROISegmenter.segment(image)
    binary = mask.astype(bool)
    area = float(binary.sum())
    valid = image.astype(np.uint16).sum(axis=2) > 15
    valid_area = max(int(valid.sum()), 1)
    ys, xs = np.where(binary)
    if not len(xs):
        return {name: 0.0 for name in FEATURE_NAMES[:-1]} | {"seg_ok": 0.0}
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    crop = binary[y0:y1, x0:x1]
    asym_major = 1.0 - _iou(crop, np.fliplr(crop))
    asym_minor = 1.0 - _iou(crop, np.flipud(crop))
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = cv2.arcLength(max(contours, key=cv2.contourArea), True) if contours else 0.0
    compactness = np.log(max(perimeter * perimeter / (4 * np.pi * area), 1e-12))
    hull = cv2.convexHull(np.column_stack((xs, ys)).astype(np.int32))
    hull_area = max(cv2.contourArea(hull), 1.0)
    pixels = image[binary].astype(np.float32) / 255.0
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    histogram = np.histogram(gray[binary], bins=32, range=(0, 255))[0].astype(float)
    histogram /= max(histogram.sum(), 1.0)
    entropy = float(-(histogram[histogram > 0] * np.log2(histogram[histogram > 0])).sum())
    skin = gray[valid & ~binary]
    lesion_gray = gray[binary]
    diameter = np.sqrt(4 * area / np.pi) / image.shape[0]
    return {
        "asym_major": asym_major, "asym_minor": asym_minor,
        "log_compactness": float(compactness), "solidity": area / hull_area,
        "std_R": float(pixels[:, 0].std()), "std_G": float(pixels[:, 1].std()),
        "std_B": float(pixels[:, 2].std()), "entropy_gray": entropy,
        "delta_L": float(skin.mean() - lesion_gray.mean()) if len(skin) else 0.0,
        "diam_rel": float(diameter), "area_frac": area / valid_area,
        "seg_ok": float(seg_ok),
    }


def extract_features(image_paths, image_ids=None) -> pd.DataFrame:
    ids = image_ids or [Path(path).stem for path in image_paths]
    rows = []
    for image_id, path in zip(ids, image_paths):
        image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
        if image is None:
            raise FileNotFoundError(f"Unable to read image: {path}")
        rows.append({"image_id": image_id, **extract_abcd(image)})
    return pd.DataFrame(rows, columns=["image_id", *FEATURE_NAMES])
