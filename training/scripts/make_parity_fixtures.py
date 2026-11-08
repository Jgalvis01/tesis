"""
Adenda v8.0 — Fase 2: referencia en Python y fixtures de paridad JS ↔ Python.

Toma una muestra estratificada de 120 imágenes crudas de **train** de HAM10000 (semilla 42; al menos
10 por clase, o todas si hay menos; el resto se reparte en proporción a la frecuencia de cada clase)
y guarda, por imagen, en `web/tests/fixtures/` (fuera del repositorio, licencia CC BY-NC):

  <id>/original.jpg     copia exacta del archivo crudo
  <id>/decoded.png      RGB tras cv2.imread + BGR2RGB (diagnóstico del decodificador JPEG)
  <id>/resize.png       tras el redimensionado con padding
  <id>/median.png       tras el filtro de mediana
  <id>/hair.png         tras la eliminación de vello (black-hat + inpainting)
  <id>/clahe.png        tras CLAHE (= entrada del modelo; idéntica a Orchestrator.process_image)

y `fixtures.json` con nombre, clase real, probabilidades crudas y calibradas del ONNX y la decisión
en los dos modos. Las etapas se obtienen llamando a las funciones reales de `preprocessing/src`.

Uso (desde training/):
  python scripts/make_parity_fixtures.py
No usa test.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
for p in (str(TRAINING_DIR), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import cv2  # noqa: E402
import yaml  # noqa: E402

from preprocessing.src.pipeline.orchestrator import Orchestrator  # noqa: E402
from preprocessing.src.pipeline.stage_registry import StageRegistry  # noqa: E402
from preprocessing.src.preprocessing.contrast import ContrastEnhancer  # noqa: E402
from preprocessing.src.preprocessing.denoise import Denoiser  # noqa: E402
from preprocessing.src.preprocessing.resize import Resizer  # noqa: E402
from scripts.phase_e2 import CLASS_ORDER, MEL_IDX, apply_mel_threshold, apply_temperature  # noqa: E402

SPLIT_CSV = TRAINING_DIR / "splits" / "ham10000_grouped_seed42.csv"
PIPELINE_CONFIG = REPO_ROOT / "preprocessing" / "config" / "pipeline_config_384.yaml"
RAW_DIR = REPO_ROOT / "preprocessing" / "data" / "raw" / "ham10000"
MODELS_DIR = REPO_ROOT / "web" / "public" / "models"
OUT_DIR = REPO_ROOT / "web" / "tests" / "fixtures"
N_TOTAL = 120
MIN_PER_CLASS = 10
SEED = 42
STAGES = ("decoded", "resize", "median", "hair", "clahe")


def stratified_sample(rows: list[dict], n_total: int, min_per_class: int, seed: int) -> list[dict]:
    """Muestra estratificada reproducible: mínimo `min_per_class` por clase (o todas si hay menos) y
    el resto en proporción a la frecuencia (restos mayores; empates por orden de CLASS_ORDER)."""
    by_class = {c: sorted([r for r in rows if r["dx"] == c], key=lambda r: r["image_id"]) for c in CLASS_ORDER}
    alloc = {c: min(min_per_class, len(v)) for c, v in by_class.items()}
    remaining = n_total - sum(alloc.values())
    if remaining < 0:
        raise ValueError("n_total menor que la suma de mínimos por clase")
    capacity = {c: len(by_class[c]) - alloc[c] for c in CLASS_ORDER}
    total = sum(len(v) for v in by_class.values())
    quotas = {c: remaining * len(by_class[c]) / total for c in CLASS_ORDER}
    extra = {c: min(int(np.floor(quotas[c])), capacity[c]) for c in CLASS_ORDER}
    left = remaining - sum(extra.values())
    order = sorted(CLASS_ORDER, key=lambda c: (-(quotas[c] - np.floor(quotas[c])), CLASS_ORDER.index(c)))
    while left > 0:
        progressed = False
        for c in order:
            if left and extra[c] < capacity[c]:
                extra[c] += 1
                left -= 1
                progressed = True
        if not progressed:
            break
    rng = np.random.default_rng(seed)
    out = []
    for c in CLASS_ORDER:
        k = alloc[c] + extra[c]
        idx = rng.choice(len(by_class[c]), size=k, replace=False)
        out.extend(by_class[c][i] for i in sorted(idx))
    return out


def stage_outputs(rgb: np.ndarray, config: dict) -> dict[str, np.ndarray]:
    """Salida de cada etapa con las funciones reales y los parámetros de pipeline_config_384.yaml."""
    img_conf = config["image"]
    size = img_conf["target_size"]
    target = (size, size) if isinstance(size, int) else tuple(size)
    den = config["preprocessing"]["denoise"]
    con = config["preprocessing"]["contrast"]
    if not (den["active"] and con["active"] and con["apply_clahe"] and den["remove_hair"]):
        raise RuntimeError("La configuración no es la esperada por la especificación de la app web.")
    out = {"decoded": rgb}
    out["resize"] = Resizer.apply(rgb, target_size=target, strategy=img_conf["aspect_ratio_strategy"])
    out["median"] = Denoiser.apply(out["resize"], median_kernel=den["median_kernel_size"], remove_hair=False)
    out["hair"] = Denoiser.apply(out["resize"], median_kernel=den["median_kernel_size"], remove_hair=True)
    out["clahe"] = ContrastEnhancer.apply(out["hair"], apply_clahe=True, clip_limit=con["clahe_clip_limit"])
    return out


def orchestrator_output(rgb: np.ndarray, config: dict) -> np.ndarray:
    reg = StageRegistry()
    reg.register("resize", Resizer.apply)
    reg.register("denoise", Denoiser.apply)
    reg.register("contrast", ContrastEnhancer.apply)
    return Orchestrator(config, reg).process_image(rgb, save_to_disk=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--n", type=int, default=N_TOTAL)
    args = ap.parse_args()

    import onnxruntime as ort

    manifest = json.loads((MODELS_DIR / "model_manifest.json").read_text(encoding="utf-8"))
    onnx_path = MODELS_DIR / manifest["file"]
    if sha256_file(onnx_path) != manifest["sha256"]:
        raise RuntimeError("El SHA-256 del ONNX no coincide con el manifiesto.")
    T = float(manifest["temperature"])
    thresholds = {k: float(v) for k, v in manifest["thresholds"].items()}
    config = yaml.safe_load(PIPELINE_CONFIG.read_text(encoding="utf-8"))

    rows = [r for r in csv.DictReader(open(SPLIT_CSV, encoding="utf-8")) if r["split"] == "train"]
    sample = stratified_sample(rows, args.n, MIN_PER_CLASS, SEED)
    raw_index = {p.stem: p for p in args.raw_dir.rglob("*.jpg")}

    if args.out_dir.exists():
        shutil.rmtree(args.out_dir)
    args.out_dir.mkdir(parents=True)

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    items = []
    for r in sample:
        iid = r["image_id"]
        src = raw_index.get(iid)
        if src is None:
            raise FileNotFoundError(f"No se encontró {iid}.jpg en {args.raw_dir}")
        d = args.out_dir / iid
        d.mkdir()
        shutil.copy2(src, d / "original.jpg")
        bgr = cv2.imread(str(src))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        st = stage_outputs(rgb, config)
        ref = orchestrator_output(rgb, config)
        if not np.array_equal(st["clahe"], ref):
            raise RuntimeError(f"{iid}: las etapas no reproducen Orchestrator.process_image")
        for name in STAGES:
            cv2.imwrite(str(d / f"{name}.png"), cv2.cvtColor(st[name], cv2.COLOR_RGB2BGR))
        p = sess.run(None, {in_name: st["clahe"][None].astype(np.float32)})[0].astype(np.float64)
        pc = apply_temperature(p, T)
        decisions = {}
        for mode, t in thresholds.items():
            pred = int(apply_mel_threshold(pc, t)[0])
            decisions[mode] = {"threshold": t, "pred_index": pred, "pred_code": CLASS_ORDER[pred],
                               "mel_suspected": bool(pred == MEL_IDX)}
        items.append({
            "image_id": iid,
            "file": f"{iid}/original.jpg",
            "true_class": r["dx"],
            "original_size": [int(rgb.shape[1]), int(rgb.shape[0])],
            "probs_raw": p[0].tolist(),
            "probs_calibrated": pc[0].tolist(),
            "argmax_code": CLASS_ORDER[int(np.argmax(p[0]))],
            "decisions": decisions,
        })
        print(f"{len(items):3d}/{len(sample)} {iid} {r['dx']:5s} p_cal_mel={pc[0, MEL_IDX]:.3f}")

    payload = {
        "adenda": "v8.0",
        "phase": "Fase 2",
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "train (ham10000_grouped_seed42.csv)",
        "sampling": {"n": len(items), "seed": SEED, "min_per_class": MIN_PER_CLASS,
                     "per_class": {c: sum(1 for i in items if i["true_class"] == c) for c in CLASS_ORDER}},
        "stages": list(STAGES),
        "stage_format": "PNG RGB uint8 (guardado con cv2.imwrite tras RGB2BGR)",
        "opencv_version": cv2.__version__,
        "onnxruntime_version": ort.__version__,
        "model": {"file": manifest["file"], "sha256": manifest["sha256"], "temperature": T, "thresholds": thresholds},
        "classes": list(CLASS_ORDER),
        "mel_index": MEL_IDX,
        "items": items,
    }
    (args.out_dir / "fixtures.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n{len(items)} fixtures en {args.out_dir}; por clase: {payload['sampling']['per_class']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
