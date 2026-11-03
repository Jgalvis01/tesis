"""
Pruebas para B8: `preprocess_fn` y rango tras el pipeline por arquitectura (§5):
- `densenet121` y `densenet121_bilstm`: `densenet.preprocess_input` (torch) -> [-2.12, 2.65]
- `resnet50`: `resnet50.preprocess_input` (caffe, BGR) -> B/G/R en [-104, 151] / [-117, 138] / [-124, 131]
- `mobilenetv3`: identidad (`include_preprocessing=True` en el modelo) -> [0, 255]
- `cnn_bilstm`: `tf.image.per_image_standardization` -> por imagen: media ≈ 0, std ≈ 1
"""

import numpy as np
import tensorflow as tf

from src.models import (
    densenet121_builder,
    resnet50_builder,
    mobilenetv3_builder,
    densenet121_bilstm_builder,
    cnn_bilstm_builder,
    efficientnetv2s_builder,
    convnext_tiny_builder,
)


def _extreme_batch() -> tf.Tensor:
    rng = np.random.default_rng(42)
    arr = rng.uniform(0.0, 255.0, size=(4, 224, 224, 3)).astype(np.float32)
    # Incluir 0.0 y 255.0 exactos para verificar las cotas teóricas
    arr[0, 0, 0, :] = 0.0
    arr[0, 0, 1, :] = 255.0
    return tf.constant(arr, dtype=tf.float32)


def test_densenet_and_densenet_bilstm_preprocess_range():
    batch = _extreme_batch()
    for builder in (densenet121_builder, densenet121_bilstm_builder):
        out = builder.get_preprocess_fn()(tf.identity(batch)).numpy()
        assert out.min() >= -2.12 - 1e-3
        assert out.max() <= 2.65 + 1e-3
        assert np.isclose(out.min(), -2.1179, atol=0.02)
        assert np.isclose(out.max(), 2.6400, atol=0.02)


def test_resnet50_preprocess_caffe_bgr_range():
    batch = _extreme_batch()
    out = resnet50_builder.get_preprocess_fn()(tf.identity(batch)).numpy()
    # Canal 0 = B [-103.939, 151.061], Canal 1 = G [-116.779, 138.221], Canal 2 = R [-123.68, 131.32]
    b_ch, g_ch, r_ch = out[..., 0], out[..., 1], out[..., 2]
    assert -104.5 <= b_ch.min() <= -103.0 and 150.5 <= b_ch.max() <= 152.0
    assert -117.5 <= g_ch.min() <= -116.0 and 137.5 <= g_ch.max() <= 139.0
    assert -124.5 <= r_ch.min() <= -123.0 and 130.5 <= r_ch.max() <= 132.0


def test_mobilenetv3_preprocess_identity_range():
    batch = _extreme_batch()
    out = mobilenetv3_builder.get_preprocess_fn()(tf.identity(batch)).numpy()
    assert np.isclose(out.min(), 0.0, atol=1e-5)
    assert np.isclose(out.max(), 255.0, atol=1e-5)
    np.testing.assert_allclose(out, batch.numpy(), rtol=1e-6, atol=1e-6)


def test_cnn_bilstm_per_image_standardization():
    batch = _extreme_batch()
    out = cnn_bilstm_builder.get_preprocess_fn()(tf.identity(batch)).numpy()
    for i in range(out.shape[0]):
        img = out[i]
        assert abs(float(img.mean())) < 1e-4
        assert abs(float(img.std()) - 1.0) < 1e-3


def test_efficientnetv2s_and_convnext_tiny_preprocess_identity_range():
    batch = _extreme_batch()
    for builder in (efficientnetv2s_builder, convnext_tiny_builder):
        out = builder.get_preprocess_fn()(tf.identity(batch)).numpy()
        assert np.isclose(out.min(), 0.0, atol=1e-5)
        assert np.isclose(out.max(), 255.0, atol=1e-5)
        np.testing.assert_allclose(out, batch.numpy(), rtol=1e-6, atol=1e-6)


