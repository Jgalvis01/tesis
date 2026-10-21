import cv2
import numpy as np

class ROISegmenter:
    """
    Segmentación opcional de la región de interés (ROI) usando umbral Otsu.
    """
    
    @staticmethod
    def segment(image: np.ndarray):
        """Return a lesion mask and whether segmentation avoided the fallback."""
        rgb_sum = image.astype(np.uint16).sum(axis=2)
        valid = (rgb_sum > 15).astype(np.uint8)
        valid = cv2.erode(valid, np.ones((9, 9), np.uint8))
        valid_area = int(valid.sum())
        if valid_area == 0:
            return np.zeros(image.shape[:2], np.uint8), False
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blur = cv2.GaussianBlur(gray, (7, 7), 0)
        values = blur[valid > 0]
        threshold = cv2.threshold(values, 0, 255, cv2.THRESH_OTSU)[0]
        mask = ((blur < threshold) & (valid > 0)).astype(np.uint8)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        candidates = []
        for index in range(1, count):
            area = stats[index, cv2.CC_STAT_AREA]
            touches = (
                stats[index, cv2.CC_STAT_LEFT] == 0 or
                stats[index, cv2.CC_STAT_TOP] == 0 or
                stats[index, cv2.CC_STAT_LEFT] + stats[index, cv2.CC_STAT_WIDTH] >= image.shape[1] or
                stats[index, cv2.CC_STAT_TOP] + stats[index, cv2.CC_STAT_HEIGHT] >= image.shape[0]
            )
            candidates.append((area * (0.5 if touches else 1.0), index, area))
        candidates.sort(reverse=True)
        area = candidates[0][2] if candidates else 0
        if not candidates or area < 0.02 * valid_area or area > 0.90 * valid_area:
            fallback = np.zeros(image.shape[:2], np.uint8)
            center = (image.shape[1] // 2, image.shape[0] // 2)
            axes = (max(1, int(image.shape[1] * 0.3)), max(1, int(image.shape[0] * 0.3)))
            cv2.ellipse(fallback, center, axes, 0, 0, 360, 1, -1)
            return fallback, False
        return (labels == candidates[0][1]).astype(np.uint8), True

    @staticmethod
    def apply(image: np.ndarray, active=False) -> np.ndarray:
        """
        Extrae la ROI si está activo.
        """
        if not active:
            return image
            
        mask, _ = ROISegmenter.segment(image)
        return cv2.bitwise_and(image, image, mask=(mask * 255).astype(np.uint8))
