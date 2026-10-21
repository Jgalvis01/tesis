"""Create optional square ROI crops from the shared segmentation mask."""

import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.preprocessing.roi_segmentation import ROISegmenter


def crop_image(image, margin=0.15):
    mask, _ = ROISegmenter.segment(image)
    ys, xs = np.where(mask > 0)
    if len(xs) == 0:
        return cv2.resize(image, (224, 224))
    height, width = image.shape[:2]
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1 + 2 * margin)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(side / 2, 1)
    x0, x1 = int(max(0, cx - half)), int(min(width, cx + half))
    y0, y1 = int(max(0, cy - half)), int(min(height, cy + half))
    crop = image[y0:y1, x0:x1]
    return cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir")
    parser.add_argument("output_dir")
    args = parser.parse_args()
    source = Path(args.input_dir)
    target = Path(args.output_dir)
    for path in source.rglob("*.png"):
        image = cv2.imread(str(path))
        if image is None:
            raise FileNotFoundError(path)
        output = target / path.relative_to(source)
        output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output), crop_image(image))


if __name__ == "__main__":
    main()
