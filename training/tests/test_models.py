"""
Pruebas para B7 y B9:
- B7: Fase 2 `all_except_bn`, `bn_trainable` configurable, recompilar siempre.
      Parámetros entrenables = no-BN del backbone + cabeza (calculado genéricamente;
      DenseNet121+GAP: 7,134,407 con BN congelada y 7,218,055 con BN entrenable).
      El log describe lo que realmente se descongela.
- B9: Forward `(2, 7)`, softmax en float32 bajo mixed precision, 49 tokens en los BiLSTM,
      conteo de parámetros guardado.
"""

import logging
import numpy as np
import pytest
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
from src.training.trainer import (
    Trainer,
    count_trainable_params,
    compute_expected_phase2_trainable_params,
)


BUILDERS = {
    "densenet121": densenet121_builder,
    "resnet50": resnet50_builder,
    "mobilenetv3": mobilenetv3_builder,
    "densenet121_bilstm": densenet121_bilstm_builder,
    "cnn_bilstm": cnn_bilstm_builder,
}


def test_densenet121_phase2_exact_trainable_counts_and_logging(caplog):
    model = densenet121_builder.build((224, 224, 3), 7)
    base = densenet121_builder.get_base_model(model)
    trainer = Trainer(model, base, {}, densenet121_builder)

    # Primero congelar como en Fase 1
    base.trainable = False
    assert count_trainable_params(model) == 264_199

    # Fase 2 con BN congelada (bn_trainable=False)
    with caplog.at_level(logging.INFO, logger="training"):
        info_frozen = trainer._selective_unfreeze(
            densenet121_builder.get_unfreeze_prefix(), bn_trainable=False
        )
    params_no_bn = count_trainable_params(model)
    expected_no_bn = compute_expected_phase2_trainable_params(model, base, bn_trainable=False)
    assert params_no_bn == 7_134_407
    assert expected_no_bn == 7_134_407
    assert info_frozen["mode"] == "all_except_bn"
    assert "all_except_bn" in caplog.text

    # Fase 2 con BN entrenable (bn_trainable=True)
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="training"):
        info_trainable = trainer._selective_unfreeze(
            densenet121_builder.get_unfreeze_prefix(), bn_trainable=True
        )
    params_with_bn = count_trainable_params(model)
    expected_with_bn = compute_expected_phase2_trainable_params(model, base, bn_trainable=True)
    assert params_with_bn == 7_218_055
    assert expected_with_bn == 7_218_055
    assert info_trainable["mode"] == "all_including_bn"
    assert "all_including_bn" in caplog.text


@pytest.mark.parametrize("arch_name", list(BUILDERS.keys()))
def test_all_5_architectures_forward_mixed_precision_and_tokens(arch_name):
    orig_policy = tf.keras.mixed_precision.global_policy()
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        builder = BUILDERS[arch_name]
        model = builder.build((224, 224, 3), 7)
        base = builder.get_base_model(model)

        x = tf.random.uniform((2, 224, 224, 3), minval=0.0, maxval=255.0, dtype=tf.float32)
        x_prep = builder.get_preprocess_fn()(x)
        y = model(x_prep, training=False)

        assert y.shape == (2, 7), f"{arch_name}: shape esperado (2, 7), obtenido {y.shape}"
        assert y.dtype == tf.float32, f"{arch_name}: salida debe ser float32 bajo mixed_precision"
        np.testing.assert_allclose(tf.reduce_sum(y, axis=-1).numpy(), [1.0, 1.0], rtol=1e-5, atol=1e-5)

        if "bilstm" in arch_name:
            tokens_layer = model.get_layer("spatial_tokens")
            assert tokens_layer.output.shape[1:] == (49, 256), (
                f"{arch_name}: se esperaban 49 tokens de 256-d, obtenido {tokens_layer.output.shape}"
            )

        if base is not None:
            trainer = Trainer(model, base, {}, builder)
            for bn_flag in (False, True):
                trainer._selective_unfreeze(builder.get_unfreeze_prefix(), bn_trainable=bn_flag)
                actual = count_trainable_params(model)
                expected = compute_expected_phase2_trainable_params(model, base, bn_trainable=bn_flag)
                assert actual == expected, (
                    f"{arch_name} (bn_trainable={bn_flag}): actual={actual} != expected={expected}"
                )
        else:
            # cnn_bilstm (~2.98M parámetros)
            total = model.count_params()
            assert 2_800_000 <= total <= 3_200_000, f"cnn_bilstm params fuera de rango (~2.98M): {total}"
    finally:
        tf.keras.mixed_precision.set_global_policy(orig_policy)


@pytest.mark.parametrize(
    "arch_name,builder",
    [
        ("efficientnetv2s", efficientnetv2s_builder),
        ("convnext_tiny", convnext_tiny_builder),
    ],
)
def test_new_384_architectures_forward_and_norm_freezing(arch_name, builder):
    """
    Adenda v6.0 §3:
    - Forward (2, 7) a 384x384 en CPU con salida float32 bajo mixed precision.
    - En Fase 2: efficientnetv2s congela BatchNormalization; convnext_tiny congela solo BatchNorm
      y mantiene entrenables todas sus LayerNormalization.
    """
    from train import _build_registry

    reg = _build_registry()
    assert reg.get(arch_name) is builder

    orig_policy = tf.keras.mixed_precision.global_policy()
    try:
        tf.keras.mixed_precision.set_global_policy("mixed_float16")
        model = builder.build((384, 384, 3), 7)
        base = builder.get_base_model(model)

        x = tf.random.uniform((2, 384, 384, 3), minval=0.0, maxval=255.0, dtype=tf.float32)
        x_prep = builder.get_preprocess_fn()(x)
        y = model(x_prep, training=False)

        assert y.shape == (2, 7), f"{arch_name}: shape esperado (2, 7), obtenido {y.shape}"
        assert y.dtype == tf.float32, f"{arch_name}: salida debe ser float32"
        np.testing.assert_allclose(tf.reduce_sum(y, axis=-1).numpy(), [1.0, 1.0], rtol=1e-5, atol=1e-5)

        trainer = Trainer(model, base, {}, builder)
        base.trainable = False
        trainer._selective_unfreeze(builder.get_unfreeze_prefix(), bn_trainable=False)

        actual = count_trainable_params(model)
        expected = compute_expected_phase2_trainable_params(model, base, bn_trainable=False)
        assert actual == expected

        if arch_name == "convnext_tiny":
            ln_layers = [
                l for l in base.layers if isinstance(l, tf.keras.layers.LayerNormalization)
            ] + [
                sub
                for l in base.layers
                if hasattr(l, "layers")
                for sub in l.layers
                if isinstance(sub, tf.keras.layers.LayerNormalization)
            ]
            assert len(ln_layers) > 0
            assert all(l.trainable for l in ln_layers), "Todas las LayerNorm de ConvNeXtTiny deben ser entrenables en Fase 2"
        else:
            bn_layers = [l for l in base.layers if isinstance(l, tf.keras.layers.BatchNormalization)]
            assert len(bn_layers) > 0
            assert all(not l.trainable for l in bn_layers), "Todas las BatchNorm de EfficientNetV2S deben estar congeladas en Fase 2"
    finally:
        tf.keras.mixed_precision.set_global_policy(orig_policy)


