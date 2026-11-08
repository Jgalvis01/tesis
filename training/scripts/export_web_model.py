"""
Adenda v8.0 — Fase 1: exportación del modelo desplegable a ONNX para la app web.

Pasos (cada uno se detiene con código de salida != 0 si su criterio falla):
  1. Quitar mixed precision: reconstruye MobileNetV3Large (384) en float32 con el mismo builder,
     carga los pesos del `.keras` original y compara en las 1,431 imágenes de val con el criterio
     sustituto de la decisión de la PARADA 1 (opción A): argmax >= 99.5 %; error de conversión
     (mismo equipo) <= ruido del original entre equipos × 1.1; decisión MEL cambia en <= 0.5 %;
     y el paso 4 como criterio decisivo. Necesita `val_repredicted` del laboratorio.
  2. Exporta a ONNX (opset >= 17, entrada [N, 384, 384, 3] float32 con N dinámico, salida [N, 7]).
  3. Paridad Keras float32 ↔ ONNX (onnxruntime).
  4. Reproduce el preregistro de la Fase E2 con las probabilidades del ONNX.
  5. Escribe `web/public/models/mobilenetv3_seed44_384.onnx` y `model_manifest.json`.

Uso (desde training/):
  python scripts/export_web_model.py \
      --keras ../local_assets/mobilenetv3_seed44_384_DESPLEGABLE.keras \
      --val-dir ../preprocessing/data/processed_384/ham10000

No abre test, no reentrena y no toca experiments/ ni docs/resultados/fase_e*.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

TRAINING_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = TRAINING_DIR.parent
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from scripts.phase_e2 import (  # noqa: E402  (mismas funciones que generaron el preregistro)
    CLASS_ORDER,
    MEL_IDX,
    apply_mel_threshold,
    apply_temperature,
    decision_metrics,
)

ARCH = "mobilenetv3"
SEED = 44
KEY = f"{ARCH}/seed{SEED}"
INPUT_SIZE = 384
N_CLASSES = len(CLASS_ORDER)
EXPECTED_KERAS_SHA256 = "d91001044039971a9a493caefea6931b41a2ba035c0e0f3e353163dc9e3f6d21"
TAG_NAME = "suite-main-v2-frozen"
RUN_DIR = "experiments/suite_main_v2/mobilenetv3/seed44"
OPSET = 17

PREREG_PATH = REPO_ROOT / "docs" / "resultados" / "fase_e2" / "preregistro.json"
TEST_SUMMARY_PATH = REPO_ROOT / "docs" / "resultados" / "fase_e2" / "deployable_test_summary.json"
SPLIT_CSV = TRAINING_DIR / "splits" / "ham10000_grouped_seed42.csv"
DEFAULT_OUT_DIR = REPO_ROOT / "web" / "public" / "models"
DEFAULT_WORK_DIR = REPO_ROOT / "local_assets" / "export_work"
REPORT_PATH = REPO_ROOT / "docs" / "resultados" / "app_web_export.json"
ONNX_NAME = "mobilenetv3_seed44_384.onnx"
MANIFEST_NAME = "model_manifest.json"

# Criterios de la Adenda v8.0 §2
F32_ARGMAX_MIN = 0.995          # argmax igual en >= 99.5 %
# Criterio inicial del paso 1 (sustituido en la decisión de la PARADA 1; se sigue reportando):
F32_DMEL_MAX = 0.01             # |Δp_mel| <= 0.01 ...
F32_DMEL_FRAC = 0.99            # ... en el 99 % de las imágenes
# Criterio sustituto del paso 1 (decisión PARADA 1, opción A):
F32_NOISE_FACTOR = 1.1          # p99 y máx de |Δp_mel| <= los del original entre equipos × 1.1
F32_DECISION_CHANGE_MAX = 0.005  # decisión de melanoma cambia en <= 0.5 % de val en cada modo
ONNX_DP_MAX = 1e-4              # |Δp| máximo Keras f32 ↔ ONNX
PREREG_F1_TOL = 0.005           # Macro-F1 argmax ± 0.005
PREREG_OP_TOL = 0.01            # sens/spec/acc MEL ± 0.01

CLASS_NAMES_ES = {
    "akiec": "Queratosis actínica / carcinoma intraepidérmico",
    "bcc": "Carcinoma basocelular",
    "bkl": "Lesión queratósica benigna",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Nevo melanocítico",
    "vasc": "Lesión vascular",
}

PREPROCESSING_SPEC = {
    "source": "preprocessing/src (orchestrator, resize.py, denoise.py, contrast.py) + preprocessing/config/pipeline_config_384.yaml",
    "opencv_version": None,  # se rellena con cv2.__version__
    "input_decode": "RGB uint8 (cv2.imread + COLOR_BGR2RGB; orientación EXIF aplicada; alfa descartado)",
    "stages": [
        {
            "name": "resize",
            "color_space": "RGB",
            "op": "pad",
            "target": [INPUT_SIZE, INPUT_SIZE],
            "scale": "min(384/w, 384/h)",
            "new_size_rounding": "int() (truncado)",
            "interpolation": "INTER_AREA",
            "padding": {"type": "BORDER_CONSTANT", "value": [0, 0, 0],
                        "top": "(384-new_h)//2", "left": "(384-new_w)//2"},
        },
        {"name": "median", "color_space": "RGB", "op": "medianBlur", "ksize": 3},
        {
            "name": "hair",
            "color_space": "RGB (máscara en gris COLOR_RGB2GRAY)",
            "op": "blackhat + threshold + inpaint",
            "kernel": {"shape": "MORPH_CROSS", "size": [17, 17]},
            "threshold": {"value": 10, "max": 255, "type": "THRESH_BINARY"},
            "inpaint": {"radius": 1, "method": "INPAINT_TELEA"},
        },
        {
            "name": "clahe",
            "color_space": "RGB → LAB (8 bits) → RGB",
            "op": "createCLAHE sobre el canal L",
            "clip_limit": 2.0,
            "tile_grid_size": [8, 8],
        },
    ],
    "disabled": ["illumination_correction", "roi_segmentation", "normalize"],
    "model_input": "RGB float32 en [0, 255] (el reescalado a [-1, 1] está dentro del grafo)",
}


# ---------------------------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git_out(args: list[str]) -> str | None:
    r = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=_json_default)
        f.write("\n")


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def prereg_deployable(prereg: dict) -> dict:
    """T y umbrales del modelo desplegable, leídos del preregistro (no escritos a mano)."""
    dep = prereg["deployable"]
    if dep["key"] != KEY:
        raise RuntimeError(f"El preregistro declara como desplegable {dep['key']}, no {KEY}.")
    op = prereg["operating_points"][KEY]
    cand = next(c for c in prereg["candidates"] if c["key"] == KEY)
    return {
        "T": float(dep["T"]),
        "t_equilibrado": float(op["equilibrado"]["t"]),
        "t_alta_sensibilidad": float(op["alta_sensibilidad"]["t"]),
        "op": op,
        "checkpoint_sha256": cand["checkpoint_sha256"],
        "input_size": int(cand["input_size"]),
        "macro_f1_val": float(prereg["val_metrics_repredicted"][KEY]["macro_f1"]),
    }


def val_items(val_dir: Path) -> tuple[list[str], np.ndarray]:
    """Imágenes de val en orden de image_id, con su etiqueta según CLASS_ORDER."""
    import csv

    rows = [r for r in csv.DictReader(open(SPLIT_CSV, encoding="utf-8")) if r["split"] == "val"]
    rows.sort(key=lambda r: r["image_id"])
    ids = [r["image_id"] for r in rows]
    missing = [i for i in ids if not (val_dir / f"{i}.png").exists()]
    if missing:
        raise FileNotFoundError(f"Faltan {len(missing)} PNG de val en {val_dir} (p. ej. {missing[:3]}).")
    y = np.array([CLASS_ORDER.index(r["dx"]) for r in rows], dtype=int)
    return ids, y


def iter_batches(val_dir: Path, ids: list[str], batch: int):
    """Carga los PNG como en el entrenamiento: decode_png(channels=3) → RGB uint8 → float32."""
    import tensorflow as tf

    for s in range(0, len(ids), batch):
        imgs = []
        for i in ids[s:s + batch]:
            img = tf.io.decode_png(tf.io.read_file(str(val_dir / f"{i}.png")), channels=3).numpy()
            if img.shape != (INPUT_SIZE, INPUT_SIZE, 3):
                raise ValueError(f"{i}.png mide {img.shape}, se esperaba ({INPUT_SIZE}, {INPUT_SIZE}, 3).")
            imgs.append(img)
        yield np.stack(imgs).astype(np.float32)


def predict_keras(model, val_dir: Path, ids: list[str], batch: int) -> np.ndarray:
    out = []
    for x in iter_batches(val_dir, ids, batch):
        out.append(np.asarray(model(x, training=False), dtype=np.float64))
    return np.concatenate(out)


def predict_onnx(onnx_path: Path, val_dir: Path, ids: list[str], batch: int) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out = []
    for x in iter_batches(val_dir, ids, batch):
        out.append(np.asarray(sess.run(None, {in_name: x})[0], dtype=np.float64))
    return np.concatenate(out)


def cached(work_dir: Path, name: str, fn, force: bool = False) -> np.ndarray:
    path = work_dir / f"{name}.npy"
    if path.exists() and not force:
        print(f"  (caché) {path.name}")
        return np.load(path)
    arr = fn()
    work_dir.mkdir(parents=True, exist_ok=True)
    np.save(path, arr)
    return arr


# ---------------------------------------------------------------------------------------------
# Paso 1 — modelo float32
# ---------------------------------------------------------------------------------------------
def build_float32_model(keras_path: Path):
    import keras

    original = keras.models.load_model(str(keras_path), compile=False)
    policies = {}

    def walk(layer):
        for sub in getattr(layer, "layers", []):
            policies[sub.dtype_policy.name] = policies.get(sub.dtype_policy.name, 0) + 1
            walk(sub)

    walk(original)

    keras.mixed_precision.set_global_policy("float32")
    from src.models.mobilenetv3_builder import build

    f32 = build(input_shape=(INPUT_SIZE, INPUT_SIZE, 3), n_classes=N_CLASSES)
    w_orig = original.get_weights()
    w_new = f32.get_weights()
    if len(w_orig) != len(w_new) or any(a.shape != b.shape for a, b in zip(w_orig, w_new)):
        raise RuntimeError("La arquitectura reconstruida no coincide con la del .keras (pesos distintos).")
    f32.set_weights([np.asarray(w, dtype=np.float32) for w in w_orig])

    f32_policies = {}

    def walk32(layer):
        for sub in getattr(layer, "layers", []):
            f32_policies[sub.dtype_policy.name] = f32_policies.get(sub.dtype_policy.name, 0) + 1
            walk32(sub)

    walk32(f32)
    if set(f32_policies) != {"float32"}:
        raise RuntimeError(f"El modelo reconstruido conserva políticas no float32: {f32_policies}")
    return original, f32, policies


def _dmel_stats(d: np.ndarray) -> dict:
    return {"p99": float(np.quantile(d, 0.99)), "max": float(d.max()), "frac_le_0.01": float(np.mean(d <= 0.01))}


def lab_assignment(p_ref: np.ndarray, y: np.ndarray, p_lab: np.ndarray, y_lab: np.ndarray) -> np.ndarray:
    """Índice de la fila del laboratorio que corresponde a cada imagen local.

    El orden del val del laboratorio no es reproducible (rglob en Linux), así que se empareja por
    contenido: asignación óptima L1 de los vectores de probabilidad dentro de cada clase, usando
    `p_ref` (el modelo original, el mismo que generó `p_lab`)."""
    from scipy.optimize import linear_sum_assignment

    if sorted(y_lab.tolist()) != sorted(y.tolist()):
        raise RuntimeError("Las etiquetas de val del laboratorio no coinciden con las locales.")
    idx = np.full(len(y), -1, dtype=int)
    for c in range(N_CLASSES):
        a, b = np.where(y == c)[0], np.where(y_lab == c)[0]
        if len(a) == 0:
            continue
        cost = np.abs(p_ref[a][:, None, :] - p_lab[b][None, :, :]).sum(-1)
        r, cidx = linear_sum_assignment(cost)
        idx[a[r]] = b[cidx]
    return idx


def check_float32(p_orig: np.ndarray, p_f32: np.ndarray, y: np.ndarray, dep: dict,
                  p_lab: np.ndarray, y_lab: np.ndarray, gpu_gpu_max: float) -> dict:
    """Paso 1 con el criterio sustituto (decisión PARADA 1, opción A).

    Comparaciones de |Δp_mel| (sin calibrar):
      - float32 ↔ original en este equipo (CPU, mixed precision)
      - original CPU ↔ original GPU del laboratorio (`val_repredicted`): reproducibilidad entre equipos
      - float32 ↔ original GPU del laboratorio
      - GPU ↔ GPU: guardado vs re-predicho en el laboratorio (del preregistro; solo máximo, todas las clases)
    Condición 2 (texto definitivo, aclaración de la PARADA 1): p99 y máximo de |Δp_mel| de float32 ↔
    original en el mismo equipo <= p99 y máximo de original CPU ↔ original GPU × 1.1. Así se aísla el
    error de conversión y se compara con el ruido del original entre equipos. La primera redacción decía
    por error "GPU del laboratorio" (float32 ↔ GPU, que mezcla los dos errores); se sigue reportando
    como `literal_initial_wording` para que quede a la vista, pero no decide."""
    agree = float(np.mean(np.argmax(p_orig, 1) == np.argmax(p_f32, 1)))
    d_f32_cpu = np.abs(p_orig[:, MEL_IDX] - p_f32[:, MEL_IDX])
    idx = lab_assignment(p_orig, y, p_lab, y_lab)
    d_cpu_gpu = np.abs(p_orig[:, MEL_IDX] - p_lab[idx, MEL_IDX])
    d_f32_gpu = np.abs(p_f32[:, MEL_IDX] - p_lab[idx, MEL_IDX])
    s_f32_cpu, s_cpu_gpu, s_f32_gpu = _dmel_stats(d_f32_cpu), _dmel_stats(d_cpu_gpu), _dmel_stats(d_f32_gpu)
    lim = {"p99": s_cpu_gpu["p99"] * F32_NOISE_FACTOR, "max": s_cpu_gpu["max"] * F32_NOISE_FACTOR}

    pc_o, pc_f = apply_temperature(p_orig, dep["T"]), apply_temperature(p_f32, dep["T"])
    changes = {}
    for mode, t in (("equilibrado", dep["t_equilibrado"]), ("alta_sensibilidad", dep["t_alta_sensibilidad"])):
        mo = apply_mel_threshold(pc_o, t) == MEL_IDX
        mf = apply_mel_threshold(pc_f, t) == MEL_IDX
        n = int(np.sum(mo != mf))
        changes[mode] = {"t": t, "n_changed": n, "frac": n / len(y), "pass": bool(n / len(y) <= F32_DECISION_CHANGE_MAX)}

    c1 = bool(agree >= F32_ARGMAX_MIN)
    c2_literal = bool(s_f32_gpu["p99"] <= lim["p99"] and s_f32_gpu["max"] <= lim["max"])
    c2_same_device = bool(s_f32_cpu["p99"] <= lim["p99"] and s_f32_cpu["max"] <= lim["max"])
    c3 = all(v["pass"] for v in changes.values())
    return {
        "n": int(len(p_orig)),
        "comparisons_dmel": {
            "float32_vs_original_cpu": s_f32_cpu,
            "original_cpu_vs_original_gpu": s_cpu_gpu,
            "float32_vs_original_gpu": s_f32_gpu,
            "gpu_vs_gpu_preregistro": {"max_all_classes": gpu_gpu_max},
        },
        "lab_matching": "asignación óptima L1 por clase con las probabilidades del original en CPU",
        "c1_argmax": {"agree_frac": agree, "n_disagree": int(np.sum(np.argmax(p_orig, 1) != np.argmax(p_f32, 1))),
                      "min": F32_ARGMAX_MIN, "pass": c1},
        "c2_noise": {
            "limits": lim, "factor": F32_NOISE_FACTOR,
            "definitive": {"compared": "float32_vs_original_cpu (mismo equipo)", "pass": c2_same_device},
            "literal_initial_wording": {"compared": "float32_vs_original_gpu", "pass": c2_literal,
                                        "status": "redacción inicial errónea; informativo, no decide"},
            "pass": c2_same_device,
        },
        "c3_decision_change": {"max_frac": F32_DECISION_CHANGE_MAX, **changes, "pass": c3},
        "c4": "reproducción del preregistro (paso 4)",
        "initial_criterion": {"dmel_le": F32_DMEL_MAX, "frac_min": F32_DMEL_FRAC,
                              "frac_obtained": s_f32_cpu["frac_le_0.01"],
                              "pass": bool(s_f32_cpu["frac_le_0.01"] >= F32_DMEL_FRAC),
                              "status": "sustituido (decisión PARADA 1, opción A)"},
        "pass_c1_c3": bool(c1 and c2_same_device and c3),
    }


# ---------------------------------------------------------------------------------------------
# Paso 2 — exportación a ONNX
# ---------------------------------------------------------------------------------------------
def export_onnx(f32_model, onnx_path: Path) -> dict:
    import tensorflow as tf

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    attempts = []
    sig = [tf.TensorSpec([None, INPUT_SIZE, INPUT_SIZE, 3], tf.float32, name="image")]

    # Vía 1: Keras 3 model.export(format="onnx")
    try:
        f32_model.export(str(onnx_path), format="onnx", input_signature=sig, opset_version=OPSET, verbose=False)
        attempts.append({"via": "keras.Model.export(format='onnx')", "ok": True})
        return {"via": "keras.Model.export(format='onnx')", "attempts": attempts}
    except Exception as e:  # pragma: no cover - depende de las versiones instaladas
        attempts.append({"via": "keras.Model.export(format='onnx')", "ok": False, "error": f"{type(e).__name__}: {e}"[:500]})
        if onnx_path.exists():
            onnx_path.unlink()

    # Vía 2: SavedModel con model.export() y después tf2onnx
    with tempfile.TemporaryDirectory() as tmp:
        sm_dir = Path(tmp) / "saved_model"
        f32_model.export(str(sm_dir), format="tf_saved_model", input_signature=sig, verbose=False)
        cmd = [sys.executable, "-m", "tf2onnx.convert", "--saved-model", str(sm_dir),
               "--opset", str(OPSET), "--output", str(onnx_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        ok = r.returncode == 0 and onnx_path.exists()
        attempts.append({"via": "SavedModel (model.export) + tf2onnx", "ok": ok,
                         **({} if ok else {"error": r.stderr[-1500:]})})
        if not ok:
            raise RuntimeError(f"Fallaron las dos vías de exportación: {attempts}")
    return {"via": "SavedModel (model.export) + tf2onnx", "attempts": attempts}


def inspect_onnx(onnx_path: Path) -> dict:
    import onnx

    m = onnx.load(str(onnx_path))
    onnx.checker.check_model(m)
    opset = max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx"))

    def dims(vi):
        return [d.dim_param if d.dim_param else (d.dim_value if d.HasField("dim_value") else None)
                for d in vi.type.tensor_type.shape.dim]

    inp, outp = m.graph.input[0], m.graph.output[0]
    info = {
        "opset": int(opset),
        "input_name": inp.name,
        "input_shape": dims(inp),
        "input_elem_type": onnx.TensorProto.DataType.Name(inp.type.tensor_type.elem_type),
        "output_name": outp.name,
        "output_shape": dims(outp),
        "output_elem_type": onnx.TensorProto.DataType.Name(outp.type.tensor_type.elem_type),
        "size_bytes": onnx_path.stat().st_size,
        "ops": sorted({n.op_type for n in m.graph.node}),
    }
    n_dim = info["input_shape"][0]
    info["dynamic_batch"] = isinstance(n_dim, str) or n_dim in (None, 0)
    info["shape_ok"] = bool(
        info["dynamic_batch"]
        and info["input_shape"][1:] == [INPUT_SIZE, INPUT_SIZE, 3]
        and info["output_shape"][-1] == N_CLASSES
        and info["input_elem_type"] == "FLOAT"
        and info["opset"] >= OPSET
    )
    return info


# ---------------------------------------------------------------------------------------------
# Paso 3 — paridad Keras f32 ↔ ONNX
# ---------------------------------------------------------------------------------------------
def check_onnx_parity(p_f32: np.ndarray, p_onnx: np.ndarray) -> dict:
    dp = float(np.abs(p_f32 - p_onnx).max())
    agree = int(np.sum(np.argmax(p_f32, 1) == np.argmax(p_onnx, 1)))
    sums = p_onnx.sum(1)
    return {
        "n": int(len(p_f32)),
        "dp_max": dp,
        "argmax_agree": agree,
        "softmax_sum_min": float(sums.min()),
        "softmax_sum_max": float(sums.max()),
        "criteria": {"dp_max": ONNX_DP_MAX, "argmax_agree": "100 %"},
        "pass": bool(dp <= ONNX_DP_MAX and agree == len(p_f32)),
    }


# ---------------------------------------------------------------------------------------------
# Paso 4 — reproducción del preregistro
# ---------------------------------------------------------------------------------------------
def reproduce_prereg(p_onnx: np.ndarray, y: np.ndarray, dep: dict) -> dict:
    from sklearn.metrics import f1_score

    pc = apply_temperature(p_onnx, dep["T"])
    f1_argmax = float(f1_score(y, np.argmax(p_onnx, 1), average="macro", labels=list(range(N_CLASSES))))
    out = {
        "T": dep["T"],
        "argmax": {
            "macro_f1": f1_argmax,
            "registered": dep["macro_f1_val"],
            "delta": f1_argmax - dep["macro_f1_val"],
            "tol": PREREG_F1_TOL,
            "pass": bool(abs(f1_argmax - dep["macro_f1_val"]) <= PREREG_F1_TOL),
        },
    }
    ok = out["argmax"]["pass"]
    for mode, t in (("equilibrado", dep["t_equilibrado"]), ("alta_sensibilidad", dep["t_alta_sensibilidad"])):
        m = decision_metrics(y, apply_mel_threshold(pc, t), MEL_IDX)
        reg = dep["op"][mode]["metrics"]
        rows = {}
        for k in ("mel_sensitivity", "mel_specificity", "accuracy"):
            d = float(m[k]) - float(reg[k])
            rows[k] = {"onnx": float(m[k]), "registered": float(reg[k]), "delta": d, "pass": bool(abs(d) <= PREREG_OP_TOL)}
            ok = ok and rows[k]["pass"]
        rows["macro_f1"] = {"onnx": float(m["macro_f1"]), "registered": float(reg["macro_f1"])}
        out[mode] = {"t": t, "metrics": rows}
    out["pass"] = bool(ok)
    return out


def lab_reproduction(p_orig: np.ndarray, y: np.ndarray, p_lab: np.ndarray, y_lab: np.ndarray) -> dict:
    """Valida el val regenerado: el original en este equipo frente al laboratorio, emparejado por contenido."""
    idx = lab_assignment(p_orig, y, p_lab, y_lab)
    d = np.abs(p_orig - p_lab[idx]).max(1)
    return {
        "n": int(len(d)),
        "max_abs_dp_median": float(np.median(d)),
        "max_abs_dp_p95": float(np.quantile(d, 0.95)),
        "max_abs_dp_max": float(d.max()),
        "argmax_agree": int(np.sum(np.argmax(p_orig, 1) == np.argmax(p_lab[idx], 1))),
    }


# ---------------------------------------------------------------------------------------------
# Paso 5 — manifiesto
# ---------------------------------------------------------------------------------------------
def build_manifest(onnx_path: Path, onnx_info: dict, dep: dict, export_via: str, cv2_version: str) -> dict:
    summary = load_json(TEST_SUMMARY_PATH)
    if summary["key"] != KEY:
        raise RuntimeError(f"deployable_test_summary.json es de {summary['key']}, no de {KEY}.")
    ci = summary["bootstrap"]["ci95"]
    keep = ("accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "mel_sensitivity",
            "mel_specificity", "mel_precision", "mel_auc", "macro_auc_ovr")
    test_metrics = {}
    for mode in ("argmax", "equilibrado", "alta_sensibilidad"):
        m = summary["metrics"][mode]
        test_metrics[mode] = {
            "threshold": m.get("threshold"),
            "decision": m.get("decision"),
            **{k: float(m[k]) for k in keep if k in m},
            "ci95": {k: [float(v[0]), float(v[1])] for k, v in ci[mode].items()},
        }
    spec = json.loads(json.dumps(PREPROCESSING_SPEC))
    spec["opencv_version"] = cv2_version
    return {
        "name": "mobilenetv3_seed44_384",
        "version": "1.0.0",
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "origin": {
            "arch": ARCH,
            "seed": SEED,
            "recipe": "pretrained_v2",
            "run": RUN_DIR,
            "checkpoint": "last_model.keras",
            "checkpoint_sha256": dep["checkpoint_sha256"],
            "tag": TAG_NAME,
            "tag_commit": git_out(["rev-list", "-n1", TAG_NAME]),
            "export_commit": git_out(["rev-parse", "HEAD"]),
            "preregistro": "docs/resultados/fase_e2/preregistro.json",
            "export_via": export_via,
            "precision": "float32 (mixed_float16 retirado; pesos copiados del .keras)",
        },
        "file": ONNX_NAME,
        "sha256": sha256_file(onnx_path),
        "size_bytes": onnx_path.stat().st_size,
        "onnx": {"opset": onnx_info["opset"], "input_name": onnx_info["input_name"],
                 "output_name": onnx_info["output_name"]},
        "input": {
            "shape": ["N", INPUT_SIZE, INPUT_SIZE, 3],
            "layout": "NHWC",
            "dtype": "float32",
            "range": [0, 255],
            "channel_order": "RGB",
        },
        "output": {"shape": ["N", N_CLASSES], "type": "softmax_probabilities"},
        "classes": [{"index": i, "code": c, "name_es": CLASS_NAMES_ES[c]} for i, c in enumerate(CLASS_ORDER)],
        "mel_index": MEL_IDX,
        "temperature": dep["T"],
        "calibration": "p_cal = softmax(log(max(p, 1e-12)) / T)",
        "decision_rule": "mel si p_cal[mel] >= t; si no, argmax de las otras 6 clases",
        "thresholds": {"equilibrado": dep["t_equilibrado"], "alta_sensibilidad": dep["t_alta_sensibilidad"]},
        "default_mode": "alta_sensibilidad",
        "low_confidence_below": 0.40,
        "preprocessing": spec,
        "test_metrics": {
            "source": "docs/resultados/fase_e2/deployable_test_summary.json",
            "n_test": 1431,
            "bootstrap": {k: summary["bootstrap"][k] for k in ("n_boot", "seed", "method")},
            **test_metrics,
        },
    }


# ---------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--keras", type=Path, required=True)
    ap.add_argument("--val-dir", type=Path, default=REPO_ROOT / "preprocessing" / "data" / "processed_384" / "ham10000")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--work-dir", type=Path, default=DEFAULT_WORK_DIR)
    lab_default = REPO_ROOT / "local_assets" / "lab_ref" / "suite_main_v2" / "phase_e2" / "val_repredicted"
    ap.add_argument("--lab-probs", type=Path, default=lab_default / "mobilenetv3_seed44_val_probs.npy",
                    help="val_repredicted/mobilenetv3_seed44_val_probs.npy del laboratorio (respaldo modelos_main_v2_384.tar)")
    ap.add_argument("--lab-labels", type=Path, default=lab_default / "val_labels.npy",
                    help="val_repredicted/val_labels.npy del laboratorio")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--force", action="store_true", help="ignora la caché de probabilidades")
    ap.add_argument("--diagnostic", action="store_true",
                    help="continúa tras un fallo del paso 1 para reportar los pasos 2-4; el ONNX y el reporte "
                         "van a --work-dir y no se escribe el manifiesto")
    args = ap.parse_args()

    import cv2

    report: dict = {"adenda": "v8.0", "phase": "Fase 1", "diagnostic": bool(args.diagnostic),
                    "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    report_path = (args.work_dir / "app_web_export_diagnostic.json") if args.diagnostic else REPORT_PATH
    if args.diagnostic:
        args.out_dir = args.work_dir / "onnx"

    def finish(code: int) -> int:
        report["exit_code"] = code
        write_json(report_path, report)
        print(f"\nReporte: {report_path}")
        return code

    # 0. Verificaciones previas
    keras_sha = sha256_file(args.keras)
    prereg = load_json(PREREG_PATH)
    dep = prereg_deployable(prereg)
    report["keras"] = {"path": args.keras.name, "sha256": keras_sha,
                       "matches_expected": keras_sha == EXPECTED_KERAS_SHA256 == dep["checkpoint_sha256"]}
    report["preregistro"] = {"T": dep["T"], "t_equilibrado": dep["t_equilibrado"],
                             "t_alta_sensibilidad": dep["t_alta_sensibilidad"], "input_size": dep["input_size"]}
    import tensorflow as tf
    import keras
    import onnx
    import onnxruntime
    report["versions"] = {"python": sys.version.split()[0], "tensorflow": tf.__version__, "keras": keras.__version__,
                          "opencv": cv2.__version__, "onnx": onnx.__version__, "onnxruntime": onnxruntime.__version__}
    print("Versiones:", report["versions"])
    if not report["keras"]["matches_expected"]:
        print(f"SHA-256 del .keras no coincide: {keras_sha}")
        return finish(2)
    if dep["input_size"] != INPUT_SIZE:
        print(f"El preregistro declara input_size={dep['input_size']}")
        return finish(2)

    ids, y = val_items(args.val_dir)
    report["val"] = {"n": len(ids), "dir": args.val_dir.relative_to(REPO_ROOT).as_posix() if args.val_dir.is_relative_to(REPO_ROOT) else str(args.val_dir),
                     "order": "image_id ascendente", "class_counts": {c: int(np.sum(y == i)) for i, c in enumerate(CLASS_ORDER)}}
    print(f"Val: {len(ids)} imágenes")

    # 1. float32
    print("\n[1] Modelo float32")
    original, f32, policies = build_float32_model(args.keras)
    report["float32"] = {"original_policies": policies}
    p_orig = cached(args.work_dir, "val_probs_keras_original", lambda: predict_keras(original, args.val_dir, ids, args.batch), args.force)
    p_f32 = cached(args.work_dir, "val_probs_keras_float32", lambda: predict_keras(f32, args.val_dir, ids, args.batch), args.force)
    p_lab = np.load(args.lab_probs).astype(np.float64)
    y_lab = np.load(args.lab_labels).astype(int)
    gpu_gpu_max = float(prereg["val_verification"][KEY]["max_abs_prob_delta"])
    report["lab_reproduction_original"] = lab_reproduction(p_orig, y, p_lab, y_lab)
    print("Original (este equipo) frente al laboratorio:", json.dumps(report["lab_reproduction_original"], indent=1))
    report["float32"].update(check_float32(p_orig, p_f32, y, dep, p_lab, y_lab, gpu_gpu_max))
    print(json.dumps(report["float32"], indent=1, ensure_ascii=False))

    step1_ok = report["float32"]["pass_c1_c3"]
    if not step1_ok:
        print("PARADA 1: el modelo float32 no cumple las condiciones 1-3 del criterio sustituto.")
        if not args.diagnostic:
            return finish(1)
        print("(--diagnostic: se continúa para reportar los pasos 2-4)")

    # 2. ONNX
    print("\n[2] Exportación a ONNX")
    onnx_path = args.out_dir / ONNX_NAME
    report["export"] = export_onnx(f32, onnx_path)
    report["onnx"] = inspect_onnx(onnx_path)
    print(json.dumps({k: v for k, v in report["onnx"].items() if k != "ops"}, indent=1))
    if not report["onnx"]["shape_ok"]:
        print("PARADA 1: el ONNX no tiene la forma u opset esperados.")
        return finish(1)

    # 3. Paridad Keras ↔ ONNX
    print("\n[3] Paridad Keras float32 ↔ ONNX")
    p_onnx = cached(args.work_dir, "val_probs_onnx", lambda: predict_onnx(onnx_path, args.val_dir, ids, args.batch), True)
    report["onnx_parity"] = check_onnx_parity(p_f32, p_onnx)
    print(json.dumps(report["onnx_parity"], indent=1))
    if not report["onnx_parity"]["pass"]:
        print("PARADA 1: paridad Keras ↔ ONNX fallida.")
        return finish(1)

    # 4. Preregistro
    print("\n[4] Reproducción del preregistro con ONNX")
    report["prereg_reproduction"] = reproduce_prereg(p_onnx, y, dep)
    print(json.dumps(report["prereg_reproduction"], indent=1))
    if not report["prereg_reproduction"]["pass"]:
        print("PARADA 1: el ONNX no reproduce el preregistro en val.")
        return finish(1)
    report["float32"]["c4_prereg_pass"] = True
    if not step1_ok:
        return finish(1)

    # 5. Manifiesto
    print("\n[5] Manifiesto")
    manifest = build_manifest(onnx_path, report["onnx"], dep, report["export"]["via"], cv2.__version__)
    write_json(args.out_dir / MANIFEST_NAME, manifest)
    report["manifest"] = {"path": (args.out_dir / MANIFEST_NAME).relative_to(REPO_ROOT).as_posix(), "onnx_sha256": manifest["sha256"],
                          "onnx_size_bytes": manifest["size_bytes"]}
    print(json.dumps(report["manifest"], indent=1))
    report["pass"] = True
    return finish(0)


if __name__ == "__main__":
    sys.exit(main())
