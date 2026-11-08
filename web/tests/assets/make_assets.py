"""Imágenes sintéticas para las pruebas E2E (no derivan de HAM10000; se pueden versionar).

Uso: python web/tests/assets/make_assets.py   (necesita numpy y opencv-python)
"""
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parent
rng = np.random.default_rng(7)


def lesion(w: int, h: int, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    img = np.zeros((h, w, 3), np.uint8)
    img[:] = (r.integers(170, 210), r.integers(150, 185), r.integers(200, 235))  # piel (BGR)
    noise = r.normal(0, 6, (h, w, 3))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    cx, cy = w // 2 + r.integers(-w // 10, w // 10), h // 2 + r.integers(-h // 10, h // 10)
    for k in range(5):
        ax = (int(w * r.uniform(0.08, 0.22)), int(h * r.uniform(0.08, 0.22)))
        col = tuple(int(c) for c in (r.integers(20, 70), r.integers(30, 80), r.integers(60, 120)))
        cv2.ellipse(img, (int(cx + r.integers(-20, 20)), int(cy + r.integers(-20, 20))), ax, float(r.uniform(0, 180)), 0, 360, col, -1)
    img = cv2.GaussianBlur(img, (0, 0), 4)
    for _ in range(6):  # vello
        p1 = (int(r.integers(0, w)), int(r.integers(0, h)))
        p2 = (int(r.integers(0, w)), int(r.integers(0, h)))
        cv2.line(img, p1, p2, (25, 25, 30), 2)
    return img


def save(path: Path, img: np.ndarray, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower()
    params = {".jpg": [cv2.IMWRITE_JPEG_QUALITY, 85], ".webp": [cv2.IMWRITE_WEBP_QUALITY, 85]}.get(ext, [])
    ok = cv2.imwrite(str(path), img, params)
    assert ok, path


save(OUT / "sintetica_01.jpg", lesion(600, 450, 1))
save(OUT / "sintetica_02.png", lesion(450, 600, 2))
save(OUT / "sintetica_03.bmp", lesion(320, 240, 3))
save(OUT / "sintetica_04.webp", lesion(800, 600, 4))
save(OUT / "carpeta" / "lesion_a.jpg", lesion(600, 450, 11))
save(OUT / "carpeta" / "sub" / "lesion_b.jpg", lesion(600, 450, 12))
save(OUT / "carpeta" / "sub" / "profundo" / "lesion_c.png", lesion(600, 450, 13))
(OUT / "carpeta" / "notas.txt").write_text("no es una imagen\n", encoding="utf-8")
(OUT / "danada.jpg").write_bytes(b"\xff\xd8\xff\xe0 esto no es un JPEG valido " * 4)
print("ok")
