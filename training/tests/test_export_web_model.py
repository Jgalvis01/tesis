"""
Pruebas en CPU de la exportación del modelo web (Adenda v8.0, Fase 1):
- El manifiesto es coherente con el preregistro de la Fase E2 (modelo, T, umbrales, clases).
- El SHA-256 declarado en el manifiesto coincide con el del ONNX versionado.
- El ONNX tiene la forma esperada ([N, 384, 384, 3] float32 con N dinámico → [N, 7]), opset >= 17,
  y devuelve probabilidades (suma 1) para N = 1 y N = 2.
- Las métricas de test del manifiesto son las de `deployable_test_summary.json`.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from scripts.export_web_model import (
    CLASS_NAMES_ES,
    EXPECTED_KERAS_SHA256,
    KEY,
    MANIFEST_NAME,
    ONNX_NAME,
    PREREG_PATH,
    TEST_SUMMARY_PATH,
    prereg_deployable,
)
from scripts.phase_e2 import CLASS_ORDER, MEL_IDX

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "web" / "public" / "models"
ONNX_PATH = MODELS_DIR / ONNX_NAME
MANIFEST_PATH = MODELS_DIR / MANIFEST_NAME

pytestmark = pytest.mark.skipif(
    not (ONNX_PATH.exists() and MANIFEST_PATH.exists()),
    reason="ONNX o manifiesto no generados (ejecuta scripts/export_web_model.py)",
)


@pytest.fixture(scope="module")
def manifest():
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def prereg():
    with open(PREREG_PATH, encoding="utf-8") as f:
        return json.load(f)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def test_manifest_matches_preregistro(manifest, prereg):
    dep = prereg_deployable(prereg)
    assert prereg["deployable"]["key"] == KEY
    assert manifest["origin"]["arch"] == prereg["deployable"]["arch"] == "mobilenetv3"
    assert manifest["origin"]["seed"] == prereg["deployable"]["seed"] == 44
    assert manifest["origin"]["checkpoint_sha256"] == dep["checkpoint_sha256"] == EXPECTED_KERAS_SHA256
    assert manifest["temperature"] == pytest.approx(dep["T"], abs=0)
    assert manifest["thresholds"]["equilibrado"] == pytest.approx(dep["t_equilibrado"], abs=0)
    assert manifest["thresholds"]["alta_sensibilidad"] == pytest.approx(dep["t_alta_sensibilidad"], abs=0)
    # Valores esperados por la Adenda v8.0 §0
    assert manifest["temperature"] == pytest.approx(3.2933, abs=5e-5)
    assert manifest["thresholds"] == {"equilibrado": 0.2, "alta_sensibilidad": 0.11}
    assert manifest["default_mode"] == "alta_sensibilidad"


def test_manifest_classes(manifest):
    codes = [c["code"] for c in manifest["classes"]]
    assert codes == list(CLASS_ORDER) == ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
    assert [c["index"] for c in manifest["classes"]] == list(range(7))
    assert manifest["mel_index"] == MEL_IDX == 4
    assert {c["code"]: c["name_es"] for c in manifest["classes"]} == CLASS_NAMES_ES


def test_manifest_input_spec(manifest):
    assert manifest["input"] == {
        "shape": ["N", 384, 384, 3], "layout": "NHWC", "dtype": "float32",
        "range": [0, 255], "channel_order": "RGB",
    }
    names = [s["name"] for s in manifest["preprocessing"]["stages"]]
    assert names == ["resize", "median", "hair", "clahe"]


def test_onnx_sha256_matches_manifest(manifest):
    assert manifest["file"] == ONNX_NAME
    assert _sha256(ONNX_PATH) == manifest["sha256"]
    assert ONNX_PATH.stat().st_size == manifest["size_bytes"]


def test_onnx_shape_and_opset(manifest):
    onnx = pytest.importorskip("onnx")
    m = onnx.load(str(ONNX_PATH))
    onnx.checker.check_model(m)
    assert max(o.version for o in m.opset_import if o.domain in ("", "ai.onnx")) >= 17
    inp = m.graph.input[0].type.tensor_type
    out = m.graph.output[0].type.tensor_type
    assert inp.elem_type == onnx.TensorProto.FLOAT
    in_dims = [d.dim_param or d.dim_value for d in inp.shape.dim]
    out_dims = [d.dim_param or d.dim_value for d in out.shape.dim]
    assert isinstance(in_dims[0], str) or in_dims[0] == 0, "N debe ser dinámico"
    assert in_dims[1:] == [384, 384, 3]
    assert out_dims[-1] == 7
    assert m.graph.input[0].name == manifest["onnx"]["input_name"]


@pytest.mark.parametrize("n", [1, 2])
def test_onnx_runs_and_returns_probabilities(n):
    ort = pytest.importorskip("onnxruntime")
    sess = ort.InferenceSession(str(ONNX_PATH), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 255, (n, 384, 384, 3)).astype(np.float32)
    p = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    assert p.shape == (n, 7)
    assert np.all(p >= 0)
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)


def test_manifest_test_metrics_copied(manifest):
    with open(TEST_SUMMARY_PATH, encoding="utf-8") as f:
        summary = json.load(f)
    assert summary["key"] == KEY
    for mode in ("argmax", "equilibrado", "alta_sensibilidad"):
        got, ref = manifest["test_metrics"][mode], summary["metrics"][mode]
        for k in ("accuracy", "macro_f1", "mel_sensitivity", "mel_specificity", "mel_auc"):
            assert got[k] == ref[k]
            assert got["ci95"][k] == summary["bootstrap"]["ci95"][mode][k]
    assert manifest["test_metrics"]["equilibrado"]["threshold"] == manifest["thresholds"]["equilibrado"]
    assert manifest["test_metrics"]["alta_sensibilidad"]["threshold"] == manifest["thresholds"]["alta_sensibilidad"]
