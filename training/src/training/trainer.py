"""
Motor de entrenamiento en dos fases (transfer learning) o una fase (scratch).

Fase 1 — Entrenamiento del cabezal (backbone congelado).
Fase 2 — Fine-tuning con descongelamiento `all_except_bn` (y `bn_trainable` configurable),
         recompilando siempre el modelo y usando `verbose=2` (una línea por época).
"""

import logging
import tensorflow as tf
from src.training.loss_functions import get_loss, is_one_hot_loss

logger = logging.getLogger('training')


def count_trainable_params(model: tf.keras.Model) -> int:
    return int(sum(tf.keras.backend.count_params(w) for w in model.trainable_weights))


def count_total_params(model: tf.keras.Model) -> int:
    return int(model.count_params())


def compute_expected_phase2_trainable_params(
    model: tf.keras.Model,
    base_model: tf.keras.Model,
    bn_trainable: bool = False,
) -> int:
    """
    Calcula genéricamente el número esperado de parámetros entrenables en Fase 2:
    parámetros entrenables de capas no-BN del backbone (más BN si bn_trainable=True)
    + parámetros entrenables del cabezal (capas fuera de base_model).
    """
    backbone_trainable = 0
    for layer in base_model.layers:
        is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
        if is_bn and not bn_trainable:
            continue
        # En una capa activa, sus pesos entrenables son kernel/bias o gamma/beta (excluyendo moving_mean/var)
        for w in layer.weights:
            if is_bn:
                if 'gamma' in w.name or 'beta' in w.name:
                    backbone_trainable += int(tf.keras.backend.count_params(w))
            else:
                if getattr(w, 'trainable', True):
                    backbone_trainable += int(tf.keras.backend.count_params(w))

    head_trainable = 0
    for layer in model.layers:
        if layer is base_model:
            continue
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            for w in layer.weights:
                if 'gamma' in w.name or 'beta' in w.name:
                    head_trainable += int(tf.keras.backend.count_params(w))
        else:
            for w in layer.trainable_weights:
                head_trainable += int(tf.keras.backend.count_params(w))

    return backbone_trainable + head_trainable


class Trainer:
    """
    Ejecuta el entrenamiento completo en dos fases (preentrenados) o una fase (scratch).
    """

    def __init__(self, model: tf.keras.Model, base_model, config: dict, builder_module):
        self.model = model
        self.base_model = base_model
        self.config = config
        self.builder_module = builder_module
        self.verbose = int(config.get('verbose', 2))

    def train(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        callbacks_phase1: list,
        callbacks_phase2: list,
        class_weight_dict: dict = None,
        mel_class_index: int = None
    ) -> dict:
        max_epochs = int(self.config.get('max_epochs', 100))
        metrics = self._build_metrics(mel_class_index)

        if self.base_model is None:
            scratch = self.config.get('scratch', {})
            initial_lr = float(
                scratch.get('lr_start', 1e-5)
                if scratch.get('lr_schedule', 'cosine_warmup') == 'cosine_warmup'
                else scratch.get('learning_rate', 1e-3)
            )
            clipnorm = float(scratch.get('clipnorm', 1.0))
            self.model.compile(
                optimizer=self._build_optimizer(initial_lr, clipnorm=clipnorm, phase_conf=scratch),
                loss=get_loss(self.config),
                metrics=metrics,
            )
            trainable_count = count_trainable_params(self.model)
            total_count = count_total_params(self.model)
            logger.info(
                f"Entrenamiento scratch (1 fase): {total_count:,} parámetros totales, "
                f"{trainable_count:,} parámetros entrenables"
            )
            history = self.model.fit(
                train_ds,
                validation_data=val_ds,
                epochs=int(scratch.get('epochs', max_epochs)),
                callbacks=callbacks_phase1,
                verbose=self.verbose,
            )
            return {'phase1': history, 'phase2': None}

        # ── Fase 1: Cabezal (backbone congelado) ──────────────────────
        logger.info("=" * 60)
        logger.info("FASE 1 — Entrenamiento del cabezal (backbone congelado)")
        logger.info("=" * 60)

        self.base_model.trainable = False
        phase1_conf = self.config.get('phase1', {})
        phase1_lr = float(phase1_conf.get('learning_rate', 3e-4))

        self.model.compile(
            optimizer=self._build_optimizer(phase1_lr, clipnorm=1.0, phase_conf=phase1_conf),
            loss=get_loss(self.config),
            metrics=metrics
        )

        trainable_count = count_trainable_params(self.model)
        total_count = count_total_params(self.model)
        logger.info(
            f"Parámetros Fase 1: {total_count:,} totales, "
            f"{trainable_count:,} entrenables (solo cabezal, backbone congelado)"
        )

        history_phase1 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(self.config.get('phase1', {}).get('epochs', 15)),
            callbacks=callbacks_phase1,
            verbose=self.verbose,
        )

        # ── Fase 2: Fine-tuning ───────────────────────────────────────
        phase2_conf = self.config.get('phase2', {})
        if not phase2_conf.get('enabled', True):
            logger.info("Fase 2 desactivada en configuración. Finalizando.")
            return {'phase1': history_phase1, 'phase2': None}

        logger.info("=" * 60)
        logger.info("FASE 2 — Fine-tuning del backbone")
        logger.info("=" * 60)

        unfreeze_prefix = self.builder_module.get_unfreeze_prefix()
        bn_trainable = bool(phase2_conf.get('bn_trainable', False))
        unfreeze_info = self._selective_unfreeze(
            unfreeze_prefix,
            bn_trainable=bn_trainable,
        )

        # Recompilar siempre tras cambiar trainable
        metrics_p2 = self._build_metrics(mel_class_index)
        self.model.compile(
            optimizer=self._build_optimizer(
                self._phase2_learning_rate(phase2_conf, train_ds),
                clipnorm=1.0,
                phase_conf=phase2_conf,
            ),
            loss=get_loss(self.config),
            metrics=metrics_p2
        )

        trainable_count_p2 = count_trainable_params(self.model)
        logger.info(
            f"Parámetros entrenables Fase 2: {trainable_count_p2:,} "
            f"(modo='{unfreeze_info['mode']}', bn_trainable={bn_trainable}, "
            f"capas backbone entrenables={unfreeze_info['unfrozen_layers']}, "
            f"capas backbone congeladas={unfreeze_info['frozen_layers']})"
        )

        history_phase2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(phase2_conf.get('epochs', 40)),
            callbacks=callbacks_phase2,
            verbose=self.verbose,
        )

        return {'phase1': history_phase1, 'phase2': history_phase2}

    def train_phase2_only(
        self,
        train_ds: tf.data.Dataset,
        val_ds: tf.data.Dataset,
        callbacks_phase2: list,
        class_weight_dict: dict = None,
        mel_class_index: int = None
    ) -> dict:
        phase2_conf = self.config.get('phase2', {})
        if not phase2_conf.get('enabled', True):
            logger.info("Fase 2 desactivada en configuración. Nada que reanudar.")
            return {'phase1': None, 'phase2': None}

        logger.info("=" * 60)
        logger.info("REANUDACIÓN — FASE 2 (Fine-tuning)")
        logger.info("=" * 60)

        unfreeze_prefix = self.builder_module.get_unfreeze_prefix()
        bn_trainable = bool(phase2_conf.get('bn_trainable', False))
        unfreeze_info = self._selective_unfreeze(
            unfreeze_prefix,
            bn_trainable=bn_trainable,
        )

        metrics_p2 = self._build_metrics(mel_class_index)
        self.model.compile(
            optimizer=self._build_optimizer(
                self._phase2_learning_rate(phase2_conf, train_ds),
                clipnorm=1.0,
                phase_conf=phase2_conf,
            ),
            loss=get_loss(self.config),
            metrics=metrics_p2
        )

        trainable_count = count_trainable_params(self.model)
        logger.info(
            f"Parámetros entrenables Fase 2: {trainable_count:,} "
            f"(modo='{unfreeze_info['mode']}', bn_trainable={bn_trainable}, "
            f"capas backbone entrenables={unfreeze_info['unfrozen_layers']}, "
            f"capas backbone congeladas={unfreeze_info['frozen_layers']})"
        )

        history_phase2 = self.model.fit(
            train_ds,
            validation_data=val_ds,
            epochs=int(phase2_conf.get('epochs', 40)),
            callbacks=callbacks_phase2,
            verbose=self.verbose,
        )

        return {'phase1': None, 'phase2': history_phase2}

    def _phase2_learning_rate(self, phase2_conf: dict, train_ds):
        initial = float(phase2_conf.get('learning_rate', 5e-5))
        if phase2_conf.get('lr_schedule') == 'cosine_warmup':
            return float(phase2_conf.get('lr_start', 1e-5))
        return initial

    def _selective_unfreeze(self, prefix: str, bn_trainable: bool = False) -> dict:
        """
        Descongela las capas del backbone según `prefix` y `bn_trainable`.
        Cuando `prefix == 'all_except_bn'`, habilita todas las capas del backbone
        excepto BatchNormalization (salvo que `bn_trainable=True`).
        """
        self.base_model.trainable = True
        unfrozen_count = 0
        frozen_count = 0
        bn_frozen_count = 0

        if prefix in ("all_except_bn", "", None):
            mode_desc = "all_except_bn" if not bn_trainable else "all_including_bn"
            for layer in self.base_model.layers:
                is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
                layer.trainable = bool(bn_trainable or not is_bn)
                if hasattr(layer, "layers"):
                    for sub in layer.layers:
                        sub.trainable = bool(
                            bn_trainable or not isinstance(sub, tf.keras.layers.BatchNormalization)
                        )
                if layer.trainable:
                    unfrozen_count += 1
                else:
                    frozen_count += 1
                    if is_bn:
                        bn_frozen_count += 1
            logger.info(
                f"Fine-tuning ({mode_desc}): {unfrozen_count} capas del backbone descongeladas, "
                f"{frozen_count} capas congeladas ({bn_frozen_count} BatchNorm)"
            )
            return {
                "mode": mode_desc,
                "unfrozen_layers": unfrozen_count,
                "frozen_layers": frozen_count,
                "bn_frozen_layers": bn_frozen_count,
            }

        prefixes = [p.strip() for p in prefix.split(',')]
        for layer in self.base_model.layers:
            matches_prefix = any(layer.name.startswith(p) for p in prefixes)
            if matches_prefix:
                is_bn = isinstance(layer, tf.keras.layers.BatchNormalization)
                layer.trainable = bool(bn_trainable or not is_bn)
                if layer.trainable:
                    unfrozen_count += 1
                else:
                    frozen_count += 1
                    bn_frozen_count += 1
            else:
                layer.trainable = False
                frozen_count += 1

        logger.info(
            f"Fine-tuning (prefijos={prefixes}, bn_trainable={bn_trainable}): "
            f"{unfrozen_count} capas descongeladas, {frozen_count} capas congeladas "
            f"({bn_frozen_count} BatchNorm)"
        )
        return {
            "mode": f"prefix:{prefix}",
            "unfrozen_layers": unfrozen_count,
            "frozen_layers": frozen_count,
            "bn_frozen_layers": bn_frozen_count,
        }

    def _build_optimizer(
        self,
        learning_rate: float,
        clipnorm: float = 1.0,
        phase_conf: dict | None = None,
    ) -> tf.keras.optimizers.Optimizer:
        phase_conf = phase_conf or {}
        opt_name = str(
            phase_conf.get('optimizer', self.config.get('optimizer', 'adam'))
        ).lower()
        weight_decay = float(
            phase_conf.get('weight_decay', self.config.get('weight_decay', 0.0))
        )
        if opt_name == 'adamw' or weight_decay > 0.0:
            return tf.keras.optimizers.AdamW(
                learning_rate=learning_rate,
                weight_decay=weight_decay,
                clipnorm=clipnorm,
            )
        return tf.keras.optimizers.Adam(
            learning_rate=learning_rate,
            clipnorm=clipnorm,
        )

    def _build_metrics(self, mel_class_index: int = None) -> list:
        acc_metric = (
            tf.keras.metrics.CategoricalAccuracy(name='accuracy')
            if is_one_hot_loss(self.config)
            else tf.keras.metrics.SparseCategoricalAccuracy(name='accuracy')
        )
        metrics = [acc_metric]
        if mel_class_index is not None:
            metrics.append(
                SparseClassRecall(
                    class_id=mel_class_index,
                    name='recall_mel'
                )
            )
        return metrics


class SparseClassRecall(tf.keras.metrics.Metric):
    """Recall para una clase específica con etiquetas sparse (enteros) o one-hot."""

    def __init__(self, class_id: int = 4, name: str = 'sparse_class_recall', **kwargs):
        super().__init__(name=name, **kwargs)
        self.class_id = class_id
        self.true_positives = self.add_weight(
            name='true_positives', shape=(), initializer='zeros'
        )
        self.false_negatives = self.add_weight(
            name='false_negatives', shape=(), initializer='zeros'
        )

    def update_state(self, y_true, y_pred, sample_weight=None):
        y_true_t = tf.convert_to_tensor(y_true)
        if y_true_t.shape.rank == 2 and (y_true_t.shape[-1] is None or y_true_t.shape[-1] > 1):
            y_true_idx = tf.cast(tf.argmax(y_true_t, axis=-1), tf.int32)
        else:
            y_true_idx = tf.cast(tf.reshape(y_true_t, [-1]), tf.int32)
        y_true_binary = tf.cast(tf.equal(y_true_idx, self.class_id), tf.float32)
        y_pred_binary = tf.cast(
            tf.equal(tf.argmax(y_pred, axis=-1), self.class_id), tf.float32
        )

        tp = tf.reduce_sum(y_true_binary * y_pred_binary)
        fn = tf.reduce_sum(y_true_binary * (1.0 - y_pred_binary))

        self.true_positives.assign_add(tp)
        self.false_negatives.assign_add(fn)

    def result(self):
        denominator = self.true_positives + self.false_negatives
        return tf.cond(
            denominator > 0,
            lambda: self.true_positives / denominator,
            lambda: tf.constant(0.0)
        )

    def reset_state(self):
        self.true_positives.assign(0.0)
        self.false_negatives.assign(0.0)

    def get_config(self):
        config = super().get_config()
        config['class_id'] = self.class_id
        return config
