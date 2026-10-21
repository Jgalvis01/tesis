import cv2
import numpy as np

from src.preprocessing.abcd_features import extract_abcd


def test_circle_has_low_asymmetry_and_compactness():
    image = np.full((224, 224, 3), 180, dtype=np.uint8)
    cv2.circle(image, (112, 112), 40, (40, 40, 40), -1)
    features = extract_abcd(image)
    assert features["asym_major"] < 0.05
    assert features["asym_minor"] < 0.05
    assert abs(features["log_compactness"]) < 0.15
    assert np.isfinite(list(features.values())).all()
